"""Unit tests for the L4 ReAct engine."""

import json
import unittest

from services.react_engine import (
    MAX_STEPS,
    ReActEngine,
    ToolResult,
    ToolSpec,
)


class FakeReActLLM:
    def __init__(self, responses, repeat_last=False):
        self.responses = list(responses)
        self.repeat_last = repeat_last
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        if not self.responses:
            raise RuntimeError("no fake response configured")
        if self.repeat_last and len(self.responses) == 1:
            return self.responses[0]
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _decision(thought, action, action_input=None):
    return json.dumps(
        {
            "thought": thought,
            "action": action,
            "action_input": action_input or {},
        },
        ensure_ascii=False,
    )


def _book_viewing_tool(executor):
    return ToolSpec(
        name="book_viewing",
        description="预约看车",
        required_params=["car_id", "appointment_time", "contact_phone"],
        param_types={
            "car_id": str,
            "appointment_time": str,
            "contact_phone": str,
        },
        executor=executor,
    )


class ReActEngineTests(unittest.TestCase):
    def test_react_completes_in_one_step_final_answer(self):
        # 直接给最终答案时也要留下完整的一步审计轨迹。
        llm = FakeReActLLM(
            [_decision("信息已经足够", "FINAL_ANSWER", {"answer": "已为您处理"})]
        )

        result = ReActEngine(llm, tools={}).run("帮我处理一下")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "已为您处理")
        self.assertEqual(len(result.steps), 1)
        self.assertEqual(result.steps[0].action, "FINAL_ANSWER")
        self.assertEqual(result.aborted_reason, "")

    def test_react_calls_tool_then_finishes(self):
        # ReAct 应执行工具，把 observation 带入下一步后再结束。
        calls = []

        def executor(params):
            calls.append(dict(params))
            return ToolResult(True, {"appointment_id": "apt_001"})

        llm = FakeReActLLM(
            [
                _decision(
                    "先预约",
                    "book_viewing",
                    {
                        "car_id": "car_002",
                        "appointment_time": "明天下午",
                        "contact_phone": "13800000000",
                    },
                ),
                _decision("预约成功", "FINAL_ANSWER", {"answer": "预约已提交"}),
            ]
        )

        result = ReActEngine(
            llm,
            tools={"book_viewing": _book_viewing_tool(executor)},
        ).run("预约看第二辆")

        self.assertTrue(result.success)
        self.assertEqual(result.answer, "预约已提交")
        self.assertEqual(len(result.steps), 2)
        self.assertEqual(calls[0]["car_id"], "car_002")
        self.assertIn("apt_001", result.steps[0].observation)

    def test_react_aborts_on_max_steps(self):
        # 连续无法完成时必须在第 5 步熔断，不能无限循环。
        llm = FakeReActLLM(
            [_decision("继续尝试", "missing_tool", {})],
            repeat_last=True,
        )

        result = ReActEngine(llm, tools={}).run("一直尝试")

        self.assertFalse(result.success)
        self.assertEqual(result.aborted_reason, "MAX_STEPS")
        self.assertEqual(len(result.steps), MAX_STEPS)
        self.assertEqual(llm.calls, MAX_STEPS)

    def test_react_aborts_on_token_budget(self):
        # 单次推理估算超过 4000 token 时必须立即熔断。
        llm = FakeReActLLM(
            [_decision("测" * 3000, "FINAL_ANSWER", {"answer": "不应返回"})]
        )

        result = ReActEngine(llm, tools={}).run("测试预算")

        self.assertFalse(result.success)
        self.assertEqual(result.aborted_reason, "TOKEN_BUDGET")
        self.assertGreater(result.total_tokens, 4000)
        self.assertEqual(len(result.steps), 1)

    def test_react_handles_unknown_tool(self):
        # 未知工具应成为 observation，让模型有机会修正，而不是直接抛错。
        llm = FakeReActLLM(
            [
                _decision("先调用", "not_exists", {}),
                _decision("改为回答", "FINAL_ANSWER", {"answer": "已修正"}),
            ]
        )

        result = ReActEngine(llm, tools={}).run("调用一个工具")

        self.assertTrue(result.success)
        self.assertIn("未知工具", result.steps[0].observation)
        self.assertEqual(len(result.steps), 2)

    def test_react_handles_tool_schema_failure(self):
        # 缺少必填参数时应反馈 schema 错误并允许下一步补正。
        calls = []

        def executor(params):
            calls.append(dict(params))
            return ToolResult(True, {"appointment_id": "apt_002"})

        llm = FakeReActLLM(
            [
                _decision(
                    "先预约",
                    "book_viewing",
                    {"car_id": "car_002", "appointment_time": "周六"},
                ),
                _decision(
                    "补上电话",
                    "book_viewing",
                    {
                        "car_id": "car_002",
                        "appointment_time": "周六",
                        "contact_phone": "13800000000",
                    },
                ),
                _decision("完成", "FINAL_ANSWER", {"answer": "已预约"}),
            ]
        )

        result = ReActEngine(
            llm,
            tools={"book_viewing": _book_viewing_tool(executor)},
        ).run("周六预约看车")

        self.assertTrue(result.success)
        self.assertIn("参数校验失败", result.steps[0].observation)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(result.steps), 3)

    def test_react_returns_safe_result_on_llm_error(self):
        # LLM 调用异常必须转成安全失败结果，不能向上抛出。
        llm = FakeReActLLM([RuntimeError("offline")])

        result = ReActEngine(llm, tools={}).run("预约看车")

        self.assertFalse(result.success)
        self.assertTrue(result.aborted_reason.startswith("LLM_ERROR:RuntimeError:"))
        self.assertEqual(result.steps, [])

    def test_react_returns_safe_result_on_tool_error(self):
        # 工具运行时异常必须保留当前 step，并以 TOOL_ERROR 安全结束。
        def executor(params):
            raise RuntimeError("database unavailable")

        llm = FakeReActLLM(
            [
                _decision(
                    "执行预约",
                    "book_viewing",
                    {
                        "car_id": "car_002",
                        "appointment_time": "明天",
                        "contact_phone": "13800000000",
                    },
                )
            ]
        )

        result = ReActEngine(
            llm,
            tools={"book_viewing": _book_viewing_tool(executor)},
        ).run("预约看车")

        self.assertFalse(result.success)
        self.assertTrue(result.aborted_reason.startswith("TOOL_ERROR:RuntimeError:"))
        self.assertEqual(len(result.steps), 1)


if __name__ == "__main__":
    unittest.main()
