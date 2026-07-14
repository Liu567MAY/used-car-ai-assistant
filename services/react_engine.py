"""L4 ReAct loop with bounded cost, audit trace, and tool input safety."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import math
import re
from typing import Any, Callable

from services.router_l2 import _parse_llm_output


logger = logging.getLogger(__name__)

MAX_STEPS = 5
TOKEN_BUDGET = 4000


@dataclass
class ToolSpec:
    name: str
    description: str
    required_params: list[str]
    optional_params: list[str] = field(default_factory=list)
    param_types: dict[str, type | tuple[type, ...]] = field(default_factory=dict)
    executor: Callable[[dict], "ToolResult"] | None = None


@dataclass
class ToolResult:
    success: bool
    data: dict
    error: str = ""


@dataclass
class ReActStep:
    step_idx: int
    thought: str
    action: str
    action_input: dict
    observation: str
    token_used: int


@dataclass
class ReActResult:
    success: bool
    answer: str
    steps: list[ReActStep]
    total_tokens: int
    aborted_reason: str = ""


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict, tuple, set)):
        return not value
    return False


def _type_name(expected: type | tuple[type, ...]) -> str:
    if isinstance(expected, tuple):
        return "|".join(item.__name__ for item in expected)
    return expected.__name__


def validate_tool_input(tool: ToolSpec, params: Any) -> tuple[bool, str]:
    """Validate one action from ToolSpec, the single schema source."""
    if not isinstance(params, dict):
        return False, "action_input 必须是对象"

    missing = [name for name in tool.required_params if _is_missing(params.get(name))]
    if missing:
        return False, f"缺少必填参数: {', '.join(missing)}"

    for name, expected in tool.param_types.items():
        if name not in params or params[name] is None:
            continue
        value = params[name]
        if expected is int and isinstance(value, bool):
            valid_type = False
        else:
            valid_type = isinstance(value, expected)
        if not valid_type:
            return False, f"参数 {name} 必须是 {_type_name(expected)}"
    return True, ""


class ReActEngine:
    def __init__(self, llm, tools: dict[str, ToolSpec] | None = None):
        self.llm = llm
        if tools is None:
            from services.tools import TOOL_SPECS

            tools = TOOL_SPECS
        self.tools = dict(tools)

    def run(self, query: str, history: list | None = None) -> ReActResult:
        steps: list[ReActStep] = []
        total_tokens = 0
        scratchpad = ""

        for step_idx in range(MAX_STEPS):
            prompt = self._build_react_prompt(query, scratchpad, history)
            try:
                raw = self._invoke_llm(prompt)
                thought, action, action_input = self._parse_react_output(raw)
                token_used = self._estimate_tokens(raw)
            except Exception as exc:
                return ReActResult(
                    success=False,
                    answer="",
                    steps=steps,
                    total_tokens=total_tokens,
                    aborted_reason=f"LLM_ERROR:{type(exc).__name__}:{exc}",
                )

            total_tokens += token_used
            if total_tokens > TOKEN_BUDGET:
                step = ReActStep(
                    step_idx=step_idx,
                    thought=thought,
                    action=action,
                    action_input=action_input,
                    observation="TOKEN_BUDGET",
                    token_used=token_used,
                )
                steps.append(step)
                self._log_step(step)
                return ReActResult(False, "", steps, total_tokens, "TOKEN_BUDGET")

            if action == "FINAL_ANSWER":
                answer = action_input.get("answer", "")
                if not isinstance(answer, str):
                    answer = str(answer)
                step = ReActStep(
                    step_idx=step_idx,
                    thought=thought,
                    action=action,
                    action_input=action_input,
                    observation=answer,
                    token_used=token_used,
                )
                steps.append(step)
                self._log_step(step)
                return ReActResult(True, answer, steps, total_tokens)

            tool = self.tools.get(action)
            if tool is None:
                observation = f"未知工具 '{action}',可选: {list(self.tools)}"
            else:
                ok, error = self._validate_action_input(tool, action_input)
                if not ok:
                    observation = f"参数校验失败: {error}"
                elif not callable(tool.executor):
                    observation = "TOOL_ERROR:工具未配置执行器"
                else:
                    try:
                        result = tool.executor(action_input)
                    except Exception as exc:
                        observation = f"TOOL_ERROR:{type(exc).__name__}:{exc}"
                        step = ReActStep(
                            step_idx,
                            thought,
                            action,
                            action_input,
                            observation,
                            token_used,
                        )
                        steps.append(step)
                        self._log_step(step)
                        return ReActResult(False, "", steps, total_tokens, observation)
                    if not isinstance(result, ToolResult):
                        observation = "ERROR: 工具返回值不是 ToolResult"
                    else:
                        observation = (
                            json.dumps(result.data, ensure_ascii=False)
                            if result.success
                            else f"ERROR: {result.error}"
                        )

            step = ReActStep(
                step_idx=step_idx,
                thought=thought,
                action=action,
                action_input=action_input,
                observation=observation,
                token_used=token_used,
            )
            steps.append(step)
            self._log_step(step)
            scratchpad += (
                f"\nThought: {thought}\nAction: {action}\n"
                f"Action Input: {json.dumps(action_input, ensure_ascii=False)}\n"
                f"Observation: {observation}\n"
            )

        return ReActResult(False, "", steps, total_tokens, "MAX_STEPS")

    def _invoke_llm(self, prompt: str):
        invoke = getattr(self.llm, "invoke", None)
        if callable(invoke):
            return invoke(prompt)
        inner_invoke = getattr(getattr(self.llm, "llm", None), "invoke", None)
        if callable(inner_invoke):
            return inner_invoke(prompt)
        if callable(self.llm):
            return self.llm(prompt)
        raise TypeError("llm must be callable or provide invoke()")

    def _build_react_prompt(
        self,
        query: str,
        scratchpad: str,
        history: list | None,
    ) -> str:
        tool_lines = []
        for tool in self.tools.values():
            required = ", ".join(tool.required_params) or "无"
            optional = ", ".join(tool.optional_params) or "无"
            tool_lines.append(
                f"- {tool.name}: {tool.description}; 必填参数: {required}; 可选参数: {optional}"
            )
        tools_text = "\n".join(tool_lines) or "- 无可用工具"
        return (
            "你是二手车系统的 ReAct 代理。可用工具:\n"
            f"{tools_text}\n\n"
            "每次只输出 JSON,不要解释:\n"
            '{"thought":"推理","action":"工具名或 FINAL_ANSWER",'
            '"action_input":{}}\n\n'
            f"历史推理:{scratchpad or '无'}\n"
            f"用户问题:{query}\n"
            f"对话历史:{history or []}"
        )

    @staticmethod
    def _parse_react_output(raw: Any) -> tuple[str, str, dict]:
        data = _parse_llm_output(raw)
        thought = data.get("thought", "")
        action = data.get("action")
        action_input = data.get("action_input", {})
        if not isinstance(thought, str):
            raise ValueError("thought must be string")
        if not isinstance(action, str) or not action.strip():
            raise ValueError("action must be non-empty string")
        if not isinstance(action_input, dict):
            raise ValueError("action_input must be object")
        return thought.strip(), action.strip(), dict(action_input)

    @staticmethod
    def _estimate_tokens(raw: Any) -> int:
        value = getattr(raw, "content", raw)
        text = json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else str(value)
        chinese_count = len(re.findall(r"[\u3400-\u9fff]", text))
        non_chinese = re.sub(r"[\u3400-\u9fff]", " ", text)
        other_tokens = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", non_chinese))
        return max(1, math.ceil(chinese_count * 1.5 + other_tokens))

    @staticmethod
    def _validate_action_input(tool: ToolSpec, action_input: Any) -> tuple[bool, str]:
        return validate_tool_input(tool, action_input)

    @staticmethod
    def _log_step(step: ReActStep) -> None:
        logger.info(
            "ReAct step=%d thought=%r action=%s observation=%r token_used=%d",
            step.step_idx,
            step.thought,
            step.action,
            step.observation[:160],
            step.token_used,
        )
