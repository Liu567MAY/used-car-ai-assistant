"""
RouterOutput / ExecutionOutput schema for the v1.2 intent router.

The intent enum is loaded from design/intent_spec.yaml so the runtime contract
stays aligned with the machine-readable spec.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


logger = logging.getLogger(__name__)

_ROOT_DIR = Path(__file__).resolve().parents[1]
_INTENT_SPEC_PATH = _ROOT_DIR / "design" / "intent_spec.yaml"


def _load_intent_enum() -> set[str]:
    with _INTENT_SPEC_PATH.open("r", encoding="utf-8-sig") as f:
        spec = yaml.safe_load(f) or {}
    return set(spec.get("intent_enum") or [])


INTENT_ENUM = _load_intent_enum()


@dataclass
class RouterOutput:
    original_query: str = ""                                    # 用户原始输入
    resolved_query: str = ""                                    # 指代消解后的输入
    intent: str = ""                                            # 判出的意图，如 "recommend"
    confidence: float = 0.0                                     # 置信度 0~1
    slots: dict[str, Any] = field(default_factory=dict)         # 已抽取的槽位 {"budget_max": 150000}
    missing_slots: list[str] = field(default_factory=list)      # 缺的槽位 ["usage", "car_type"]
    is_complex: bool = False                                    # 是否需要 ReAct
    route_layer: str = ""                                       # 从哪层出来的 "L0"/"L2"/"L3"
    route_prob: float = 0.0                                     # L1 概率（目前没用）
    candidate_intents: list = field(default_factory=list)       # 候选意图列表
    failure_reason: str = ""                                    # 失败原因，空=正常
    need_clarify: bool = False                                  # 是否需要澄清
    clarify_question: str = ""                                  # 澄清问题文本
    clarify_options: list[str] = field(default_factory=list)    # 澄清选项
    next_node: str = ""                                         # 下一站去哪个节点
    action: str = ""                                            # 具体动作，如 "book_viewing"


@dataclass
class ExecutionOutput:
    answer: str = ""
    sources: list[Any] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    used_nodes: list[str] = field(default_factory=list)
    execution_status: str = ""
    degraded_reason: str = ""
    react_trace: list[Any] = field(default_factory=list)
    state_updates: dict[str, Any] = field(default_factory=dict)


def _warn_and_raise(message: str) -> None:
    logger.warning(message)
    raise ValueError(message)


def _is_blank_string(value: Any) -> bool:
    return isinstance(value, str) and not value.strip()


def _is_missing_value(value: Any) -> bool:
    return value is None or _is_blank_string(value)


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _normalize_string_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        _warn_and_raise(f"{field_name} must be list[str]")

    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str):
            _warn_and_raise(f"{field_name} must be list[str]")
        stripped = item.strip()
        if not stripped:
            _warn_and_raise(f"{field_name} contains blank string")
        normalized.append(stripped)
    return _unique(normalized)


def build_unknown(failure_reason: str) -> RouterOutput:
    return RouterOutput(
        intent="unknown",
        confidence=0.0,
        slots={},
        missing_slots=[],
        is_complex=False,
        route_layer="L3",
        route_prob=0.0,
        failure_reason=failure_reason,
        need_clarify=True,
        clarify_question="我没判断清楚您的需求,是想找车、看某辆车详情,还是咨询二手车知识?",
        clarify_options=["帮我推荐车", "看某辆车详情", "咨询二手车知识"],
        next_node="clarify",
        action="",
    )


def build_clarify(
    intent: str,
    missing_slots: list[str],
    question: str,
    options: list[str],
) -> RouterOutput:
    return RouterOutput(
        intent=intent,
        confidence=0.0,
        slots={},
        missing_slots=list(missing_slots),
        need_clarify=True,
        clarify_question=question,
        clarify_options=list(options),
        next_node="clarify",
    )


def build_detail_missing_car(car_ref: str) -> RouterOutput:
    return RouterOutput(
        intent="detail",
        confidence=0.0,
        slots={"car_ref": car_ref, "current_car_id": None},
        missing_slots=["current_car_id"],
        is_complex=True,
        need_clarify=True,
        clarify_question="您说的是哪一辆车?可以发车源链接,或选择推荐列表里的序号。",
        clarify_options=["先帮我推荐几辆", "我发车源链接"],
        next_node="clarify",
    )


def build_tool_call(
    tool_name: str,
    slots: dict[str, Any],
    missing_params: list[str],
) -> RouterOutput:
    normalized_missing_params = _normalize_string_list(
        missing_params,
        "missing_params",
    )
    next_node = "clarify" if normalized_missing_params else "tool"
    tool_slots = dict(slots)
    tool_slots["tool_name"] = tool_name
    tool_slots["missing_params"] = normalized_missing_params
    return RouterOutput(
        intent="tool_call",
        confidence=0.0,
        slots=tool_slots,
        missing_slots=normalized_missing_params,
        need_clarify=bool(normalized_missing_params),
        clarify_question="执行这个操作还缺少必要信息,请补充一下。" if normalized_missing_params else "",
        clarify_options=["补充时间", "补充车源", "取消操作"] if normalized_missing_params else [],
        next_node=next_node,
        action=tool_name,
    )


def build_normal(
    intent: str,
    slots: dict[str, Any],
    next_node: str,
    confidence: float,
) -> RouterOutput:
    return RouterOutput(
        intent=intent,
        confidence=confidence,
        slots=dict(slots),
        missing_slots=[],
        need_clarify=False,
        next_node=next_node,
    )


def validate(router_output: RouterOutput) -> None:
    if router_output.intent not in INTENT_ENUM:
        _warn_and_raise(f"invalid intent: {router_output.intent}")

    missing_slots = _normalize_string_list(router_output.missing_slots, "missing_slots")

    if router_output.need_clarify:
        if router_output.next_node != "clarify":
            _warn_and_raise("need_clarify=True requires next_node=clarify")
        if not isinstance(router_output.clarify_question, str) or not router_output.clarify_question.strip():
            _warn_and_raise("need_clarify=True requires non-empty clarify_question")
        clarify_options = _normalize_string_list(router_output.clarify_options, "clarify_options")
        if not clarify_options:
            _warn_and_raise("need_clarify=True requires non-empty clarify_options")

    if router_output.intent == "unknown":
        if router_output.confidence != 0.0:
            _warn_and_raise("intent=unknown requires confidence=0.0")
        if not router_output.need_clarify:
            _warn_and_raise("intent=unknown requires need_clarify=True")
        if router_output.next_node != "clarify":
            _warn_and_raise("intent=unknown requires next_node=clarify")

    if router_output.intent == "detail":
        current_car_id = router_output.slots.get("current_car_id")
        if _is_missing_value(current_car_id):
            if router_output.next_node != "clarify":
                _warn_and_raise("detail without current_car_id requires next_node=clarify")
            if "current_car_id" not in missing_slots:
                _warn_and_raise("detail without current_car_id requires missing_slots to include current_car_id")

    if router_output.intent == "tool_call":
        missing_params = _normalize_string_list(
            router_output.slots.get("missing_params"),
            "slots.missing_params",
        )
        missing_slot_set = set(missing_slots)
        unsynced = [p for p in missing_params if p not in missing_slot_set]
        if unsynced:
            _warn_and_raise(
                "tool_call missing_params must be synced to missing_slots: "
                + ",".join(str(p) for p in unsynced)
            )
        stale_slots = [slot for slot in missing_slots if slot not in set(missing_params)]
        if stale_slots:
            _warn_and_raise(
                "tool_call missing_slots must match missing_params: "
                + ",".join(stale_slots)
            )
