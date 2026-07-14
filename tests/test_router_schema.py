"""
RouterOutput / ExecutionOutput schema tests.

Pure unittest coverage for v1.2 router contract. These tests do not touch
PG, Chroma, or LLM services.
"""

import unittest

from services.router_schema import (
    RouterOutput,
    build_clarify,
    build_detail_missing_car,
    build_normal,
    build_tool_call,
    build_unknown,
    validate,
)


class RouterSchemaTests(unittest.TestCase):
    def test_build_unknown_outputs_valid_clarify_route(self):
        # 约束: unknown 必须 confidence=0.0, need_clarify=True, next_node=clarify
        out = build_unknown("LLM_FAILURE:TimeoutError")

        self.assertEqual(out.intent, "unknown")
        self.assertEqual(out.confidence, 0.0)
        self.assertTrue(out.need_clarify)
        self.assertEqual(out.next_node, "clarify")
        self.assertEqual(out.failure_reason, "LLM_FAILURE:TimeoutError")
        validate(out)

    def test_build_clarify_for_missing_slots(self):
        # 约束: 缺槽位澄清必须 need_clarify=True 且 next_node=clarify
        out = build_clarify(
            intent="recommend",
            missing_slots=["budget_max"],
            question="方便告诉我预算上限吗?",
            options=["10万以内", "10-15万"],
        )

        self.assertEqual(out.intent, "recommend")
        self.assertEqual(out.missing_slots, ["budget_max"])
        self.assertTrue(out.need_clarify)
        self.assertEqual(out.next_node, "clarify")
        validate(out)

    def test_build_detail_missing_car_routes_to_clarify(self):
        # 约束: detail 缺 current_car_id 必须澄清,不能进入 detail 节点
        out = build_detail_missing_car("这车")

        self.assertEqual(out.intent, "detail")
        self.assertEqual(out.slots["car_ref"], "这车")
        self.assertIsNone(out.slots["current_car_id"])
        self.assertEqual(out.missing_slots, ["current_car_id"])
        self.assertTrue(out.need_clarify)
        self.assertEqual(out.next_node, "clarify")
        validate(out)

    def test_build_tool_call_syncs_missing_params_to_missing_slots(self):
        # 约束: tool_call 的 slots.missing_params 必须同步到 missing_slots
        out = build_tool_call(
            tool_name="book_viewing",
            slots={"car_ref": "第二辆", "car_id": "car_002"},
            missing_params=["appointment_time"],
        )

        self.assertEqual(out.intent, "tool_call")
        self.assertEqual(out.action, "book_viewing")
        self.assertEqual(out.slots["missing_params"], ["appointment_time"])
        self.assertEqual(out.missing_slots, ["appointment_time"])
        self.assertTrue(out.need_clarify)
        self.assertEqual(out.next_node, "clarify")
        validate(out)

    def test_build_tool_call_rejects_string_missing_params(self):
        # 工厂函数必须在转换前拒绝字符串,不能把参数名拆成单字符。
        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                build_tool_call(
                    tool_name="book_viewing",
                    slots={"car_ref": "第二辆"},
                    missing_params="appointment_time",
                )

    def test_validate_rejects_intent_outside_enum(self):
        # 约束: intent 必须来自 intent_spec.yaml 的 9 个枚举值
        out = build_normal("bad_intent", {}, "recommend", 0.9)

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_clarify_with_non_clarify_next_node(self):
        # 约束: need_clarify=True 时 next_node 必须为 clarify
        out = RouterOutput(
            intent="recommend",
            need_clarify=True,
            next_node="recommend",
        )

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_unknown_with_positive_confidence(self):
        # 约束: unknown 的 confidence 必须为 0.0
        out = build_unknown("LLM_FAILURE:ParseError")
        out.confidence = 0.5

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_unknown_without_need_clarify(self):
        # 约束: unknown 必须显式进入澄清流程。
        out = RouterOutput(
            intent="unknown",
            confidence=0.0,
            need_clarify=False,
            next_node="clarify",
        )

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_detail_missing_current_car_id_to_detail_node(self):
        # 约束: detail 缺 current_car_id 时不能进入 detail 执行节点
        out = RouterOutput(
            intent="detail",
            slots={"car_ref": "这车", "current_car_id": None},
            missing_slots=["current_car_id"],
            next_node="detail",
        )

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_tool_call_missing_params_not_synced(self):
        # 约束: tool_call 的 missing_params 必须完整同步到 missing_slots
        out = RouterOutput(
            intent="tool_call",
            slots={"tool_name": "book_viewing", "missing_params": ["appointment_time"]},
            missing_slots=[],
            next_node="tool",
            action="book_viewing",
        )

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_tool_call_extra_missing_slots(self):
        # 约束: tool_call 的 missing_slots 不能保留 missing_params 中不存在的过期参数。
        out = RouterOutput(
            intent="tool_call",
            slots={"tool_name": "book_viewing", "missing_params": []},
            missing_slots=["appointment_time"],
            next_node="tool",
            action="book_viewing",
        )

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_build_normal_validates_successfully(self):
        # 约束: 正常路由不触发澄清,可进入对应业务节点
        out = build_normal(
            intent="recommend",
            slots={"budget_max": 150000, "usage": "家用"},
            next_node="recommend",
            confidence=0.9,
        )

        self.assertFalse(out.need_clarify)
        self.assertEqual(out.next_node, "recommend")
        validate(out)

    def test_validate_rejects_clarify_with_blank_question(self):
        # 约束: need_clarify=True 时 clarify_question 必须非空。
        out = RouterOutput(
            intent="recommend",
            need_clarify=True,
            next_node="clarify",
            clarify_question="   ",
            clarify_options=["10万以内"],
        )

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_clarify_with_empty_options(self):
        # 约束: need_clarify=True 时 clarify_options 必须是非空 list[str]。
        out = RouterOutput(
            intent="recommend",
            need_clarify=True,
            next_node="clarify",
            clarify_question="预算是多少?",
            clarify_options=[],
        )

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_clarify_with_non_list_options(self):
        # 约束: clarify_options 必须是 list[str],不能是字符串。
        out = RouterOutput(
            intent="recommend",
            need_clarify=True,
            next_node="clarify",
            clarify_question="预算是多少?",
            clarify_options="10万以内",
        )

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_clarify_with_blank_option(self):
        # 约束: clarify_options 每个元素必须非空。
        out = RouterOutput(
            intent="recommend",
            need_clarify=True,
            next_node="clarify",
            clarify_question="预算是多少?",
            clarify_options=[""],
        )

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_detail_missing_current_car_id_without_missing_slot(self):
        # 约束: detail 缺 current_car_id 时 missing_slots 必须包含 current_car_id。
        out = RouterOutput(
            intent="detail",
            slots={"current_car_id": "   "},
            missing_slots=[],
            need_clarify=True,
            next_node="clarify",
            clarify_question="您说的是哪一辆车?",
            clarify_options=["第一辆"],
        )

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_tool_call_missing_params_string(self):
        # 约束: tool_call missing_params 只能是 list[str],不能是字符串。
        out = RouterOutput(intent="tool_call", slots={"missing_params": "appointment_time"})

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)

    def test_validate_rejects_tool_call_missing_params_non_string_item(self):
        # 约束: tool_call missing_params 每项必须是字符串。
        out = RouterOutput(intent="tool_call", slots={"missing_params": ["appointment_time", 123]})

        with self.assertLogs("services.router_schema", level="WARNING"):
            with self.assertRaises(ValueError):
                validate(out)


if __name__ == "__main__":
    unittest.main()
