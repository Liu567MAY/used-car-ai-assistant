"""
L3 clarification layer tests.

These tests are pure unit tests and do not touch PG, Chroma, or LLM services.
"""

import unittest

from services.router_clarify import build_clarification, needs_clarification
from services.router_schema import (
    RouterOutput,
    build_detail_missing_car,
    build_normal,
    build_tool_call,
    build_unknown,
    validate,
)


class RouterClarifyTests(unittest.TestCase):
    def test_normal_knowledge_route_is_returned_unchanged(self):
        # 正常 knowledge->rag 不需要澄清,build_clarification 必须原样返回。
        output = build_normal(
            intent="knowledge",
            slots={},
            next_node="rag",
            confidence=0.9,
        )
        clarified = build_clarification(output)

        self.assertIs(clarified, output)
        self.assertFalse(clarified.need_clarify)
        self.assertEqual(clarified.next_node, "rag")
        validate(clarified)

    def test_unknown_failure_builds_generic_clarification(self):
        # L2 失败必须 unknown + clarify,不能 fallback recommend。
        output = build_unknown("LLM_FAILURE:TimeoutError")
        clarified = build_clarification(output)

        self.assertEqual(clarified.intent, "unknown")
        self.assertEqual(clarified.confidence, 0.0)
        self.assertTrue(clarified.need_clarify)
        self.assertEqual(clarified.next_node, "clarify")
        self.assertIn(clarified.route_layer, ["L3", "L2"])
        self.assertIn("找车", clarified.clarify_question)
        self.assertIn("帮我推荐车", clarified.clarify_options)
        validate(clarified)

    def test_parse_error_uses_generic_unknown_question(self):
        # 明确 PARSE_ERROR 走通用意图澄清。
        output = RouterOutput(
            intent="recommend",
            confidence=0.3,
            failure_reason="PARSE_ERROR:bad json",
        )
        clarified = build_clarification(output)

        self.assertIn("找车", clarified.clarify_question)
        validate(clarified)

    def test_recommend_missing_budget_asks_budget_even_with_failure_reason(self):
        # recommend 缺 budget_max 且存在普通 failure_reason 时,仍应优先问预算。
        output = RouterOutput(
            original_query="帮我推荐一辆家用SUV",
            resolved_query="帮我推荐一辆家用SUV",
            intent="recommend",
            confidence=0.9,
            slots={"usage": "家用", "car_type": "SUV", "budget_max": None},
            missing_slots=["budget_max"],
            route_layer="L2",
            failure_reason="LOW_CONFIDENCE",
        )
        clarified = build_clarification(output)

        self.assertEqual(clarified.intent, "recommend")
        self.assertEqual(clarified.route_layer, "L2")
        self.assertTrue(clarified.need_clarify)
        self.assertEqual(clarified.next_node, "clarify")
        self.assertIn("预算", clarified.clarify_question)
        self.assertIn("10-15万", clarified.clarify_options)
        validate(clarified)

    def test_detail_missing_car_factory_asks_car_reference(self):
        # detail 缺 current_car_id 必须澄清,不能进 detail 执行节点。
        output = build_detail_missing_car("这车")
        clarified = build_clarification(output)

        self.assertEqual(clarified.intent, "detail")
        self.assertEqual(clarified.missing_slots, ["current_car_id"])
        self.assertEqual(clarified.next_node, "clarify")
        self.assertIn("哪一辆车", clarified.clarify_question)
        validate(clarified)

    def test_detail_missing_car_field_is_auto_added_to_missing_slots(self):
        # detail 缺少 current_car_id 字段时,L3 自动补 missing_slots。
        output = RouterOutput(intent="detail", slots={"car_ref": "这车"})
        clarified = build_clarification(output)

        self.assertIn("current_car_id", clarified.missing_slots)
        self.assertEqual(clarified.next_node, "clarify")
        self.assertIn("哪一辆车", clarified.clarify_question)
        validate(clarified)

    def test_detail_current_car_id_none_triggers_clarify(self):
        # current_car_id=None 视为缺失。
        output = RouterOutput(intent="detail", slots={"current_car_id": None})
        clarified = build_clarification(output)

        self.assertIn("current_car_id", clarified.missing_slots)
        self.assertEqual(clarified.next_node, "clarify")
        validate(clarified)

    def test_detail_current_car_id_empty_string_triggers_clarify(self):
        # current_car_id="" 视为缺失。
        output = RouterOutput(intent="detail", slots={"current_car_id": ""})
        clarified = build_clarification(output)

        self.assertIn("current_car_id", clarified.missing_slots)
        self.assertEqual(clarified.next_node, "clarify")
        validate(clarified)

    def test_detail_current_car_id_blank_string_triggers_clarify(self):
        # current_car_id="   " 视为缺失。
        output = RouterOutput(intent="detail", slots={"current_car_id": "   "})
        clarified = build_clarification(output)

        self.assertIn("current_car_id", clarified.missing_slots)
        self.assertEqual(clarified.next_node, "clarify")
        validate(clarified)

    def test_detail_missing_car_never_enters_detail_node(self):
        # detail 缺车源绝不允许进入 detail 业务节点。
        output = RouterOutput(intent="detail", slots={}, next_node="detail")
        clarified = build_clarification(output)

        self.assertEqual(clarified.next_node, "clarify")
        self.assertTrue(clarified.need_clarify)
        validate(clarified)

    def test_compare_missing_second_car_asks_compare_target(self):
        # compare 缺第二辆车时,询问对比对象。
        output = RouterOutput(
            intent="compare",
            confidence=0.8,
            slots={"car_ref_1": "第一辆", "car_ref_2": None},
            missing_slots=["car_ref_2"],
            route_layer="L2",
        )
        clarified = build_clarification(output)

        self.assertEqual(clarified.intent, "compare")
        self.assertEqual(clarified.next_node, "clarify")
        self.assertIn("另一辆车", clarified.clarify_question)
        validate(clarified)

    def test_tool_call_missing_time_syncs_missing_slots(self):
        # tool_call 的 missing_params 必须同步到 missing_slots,供通用澄清逻辑处理。
        output = build_tool_call(
            tool_name="book_viewing",
            slots={"car_ref": "第二辆", "car_id": "car_002"},
            missing_params=["appointment_time"],
        )
        clarified = build_clarification(output)

        self.assertEqual(clarified.intent, "tool_call")
        self.assertEqual(clarified.action, "book_viewing")
        self.assertIn("appointment_time", clarified.missing_slots)
        self.assertEqual(clarified.missing_slots.count("appointment_time"), 1)
        self.assertEqual(clarified.next_node, "clarify")
        self.assertIn("什么时间", clarified.clarify_question)
        validate(clarified)

    def test_tool_call_missing_params_string_raises_value_error(self):
        # missing_params 是字符串时必须拒绝,不能拆成单字符。
        output = RouterOutput(intent="tool_call", slots={"missing_params": "appointment_time"})
        with self.assertRaises(ValueError):
            build_clarification(output)

    def test_tool_call_missing_params_dict_raises_value_error(self):
        # missing_params 是 dict 时必须拒绝。
        output = RouterOutput(intent="tool_call", slots={"missing_params": {"name": "appointment_time"}})
        with self.assertRaises(ValueError):
            build_clarification(output)

    def test_tool_call_missing_params_non_string_item_raises_value_error(self):
        # missing_params 含非字符串元素时必须拒绝。
        output = RouterOutput(intent="tool_call", slots={"missing_params": ["appointment_time", 123]})
        with self.assertRaises(ValueError):
            build_clarification(output)

    def test_existing_valid_clarify_text_is_preserved(self):
        # 上游已有有效澄清话术时,L3 不覆盖。
        output = RouterOutput(
            intent="recommend",
            slots={"budget_max": None},
            missing_slots=["budget_max"],
            clarify_question="您的预算大概是多少?",
            clarify_options=["8万", "12万"],
        )
        clarified = build_clarification(output)

        self.assertEqual(clarified.clarify_question, "您的预算大概是多少?")
        self.assertEqual(clarified.clarify_options, ["8万", "12万"])
        self.assertEqual(clarified.next_node, "clarify")
        validate(clarified)

    def test_blank_question_uses_template(self):
        # 空白 question 自动用槽位模板补齐。
        output = RouterOutput(
            intent="recommend",
            slots={"budget_max": None},
            missing_slots=["budget_max"],
            clarify_question="   ",
            clarify_options=["8万"],
        )
        clarified = build_clarification(output)

        self.assertIn("预算", clarified.clarify_question)
        validate(clarified)

    def test_empty_options_use_template(self):
        # 空 options 自动用模板补齐。
        output = RouterOutput(
            intent="recommend",
            slots={"budget_max": None},
            missing_slots=["budget_max"],
            clarify_question="预算是多少?",
            clarify_options=[],
        )
        clarified = build_clarification(output)

        self.assertIn("10-15万", clarified.clarify_options)
        validate(clarified)

    def test_blank_options_use_template(self):
        # [""] 这类无效 options 自动用模板补齐。
        output = RouterOutput(
            intent="recommend",
            slots={"budget_max": None},
            missing_slots=["budget_max"],
            clarify_options=[""],
        )
        clarified = build_clarification(output)

        self.assertIn("10-15万", clarified.clarify_options)
        validate(clarified)

    def test_route_layer_l2_is_preserved(self):
        # 原始 route_layer=L2 在澄清后保持不变。
        output = RouterOutput(intent="recommend", missing_slots=["budget_max"], route_layer="L2")
        clarified = build_clarification(output)

        self.assertEqual(clarified.route_layer, "L2")
        validate(clarified)

    def test_empty_route_layer_defaults_to_l3(self):
        # 空 route_layer 在澄清后设置为 L3。
        output = RouterOutput(intent="recommend", missing_slots=["budget_max"], route_layer="")
        clarified = build_clarification(output)

        self.assertEqual(clarified.route_layer, "L3")
        validate(clarified)

    def test_needs_clarification_detects_uncertain_outputs(self):
        # needs_clarification 应覆盖 unknown、missing_slots、failure_reason、detail缺车、tool缺参。
        self.assertTrue(needs_clarification(build_unknown("LLM_FAILURE")))
        self.assertTrue(needs_clarification(RouterOutput(intent="recommend", missing_slots=["budget_max"])))
        self.assertTrue(needs_clarification(RouterOutput(intent="knowledge", failure_reason="LOW_CONFIDENCE")))
        self.assertTrue(needs_clarification(RouterOutput(intent="detail", slots={"car_ref": "这车"})))
        self.assertTrue(needs_clarification(RouterOutput(intent="tool_call", slots={"missing_params": ["appointment_time"]})))

    def test_needs_clarification_false_for_complete_normal_route(self):
        # 完整的正常路由不应进入 L3。
        output = build_normal(
            intent="knowledge",
            slots={},
            next_node="rag",
            confidence=0.9,
        )
        self.assertFalse(needs_clarification(output))
        validate(output)


if __name__ == "__main__":
    unittest.main()
