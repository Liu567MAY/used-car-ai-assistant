"""
L0 rule router tests.

These tests cover pure regex routing only. They do not touch PG, Chroma, or
LLM services.
"""

import csv
import unittest
from pathlib import Path

from services.router_l0 import route_l0
from services.router_schema import validate


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "intent_eval.csv"


def _query_by_category(category: str, expected_intent: str | None = None) -> str:
    with DATA_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["category"] != category:
                continue
            if expected_intent and row["expected_intent"] != expected_intent:
                continue
            return row["query"]
    raise AssertionError(f"missing query for category={category}, intent={expected_intent}")


class RouterL0Tests(unittest.TestCase):
    def _assert_valid_if_hit(self, output):
        if output is not None:
            validate(output)

    def test_pure_chitchat_returns_chitchat(self):
        # 约束: 纯寒暄命中 L0,直接返回 chitchat。
        for query in ("你好", "谢谢你"):
            output = route_l0(query)
            self.assertIsNotNone(output)
            self.assertEqual(output.intent, "chitchat")
            self.assertEqual(output.next_node, "chitchat")
            self.assertEqual(output.route_layer, "L0")
            self.assertEqual(output.confidence, 1.0)
            validate(output)

    def test_chitchat_plus_business_returns_none(self):
        # 约束: 寒暄+业务不能被 chitchat 吞掉,交给 L1/L2。
        query = _query_by_category("chitchat_plus_business", "compare")
        self.assertEqual(query, "谢谢,顺便对比第一辆和第二辆")
        self.assertIsNone(route_l0(query))

    def test_compare_returns_compare(self):
        # 约束: 明确对比信号命中 compare。
        query = _query_by_category("compare")
        output = route_l0(query)
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "compare")
        self.assertEqual(output.next_node, "compare")
        validate(output)

    def test_tool_call_returns_tool_call_with_tool_name(self):
        # 约束: 工具动作命中 tool_call,保留 car_ref 并同步真实缺参。
        query = _query_by_category("tool_call_missing_params")
        output = route_l0(query)
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "tool_call")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("tool_name", output.slots)
        self.assertEqual(output.slots["tool_name"], "book_viewing")
        self.assertEqual(output.slots["car_ref"], "第二辆")
        self.assertIn("appointment_time", output.slots["missing_params"])
        self.assertEqual(output.missing_slots, output.slots["missing_params"])
        validate(output)

    def test_knowledge_policy_question_routes_to_rag(self):
        # 约束: 明显二手车知识/流程问题应由 L0 直达 RAG,不依赖 L2 网络。
        output = route_l0("过户需要哪些证件")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "knowledge")
        self.assertEqual(output.next_node, "rag")
        validate(output)

    def test_detail_returns_clarify_with_missing_car_id(self):
        # 约束: 第X款/这车等指代命中 detail,但缺 current_car_id 时必须先澄清。
        output = route_l0("第二款配置怎么样")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "clarify")
        self.assertEqual(output.slots["car_ref"], "第二款")
        self.assertIsNone(output.slots["current_car_id"])
        self.assertIn("current_car_id", output.missing_slots)
        self.assertTrue(output.need_clarify)
        validate(output)

    def test_detail_with_car_reference_beats_tool_call(self):
        # 车引用和配置维度同时出现时属于详情,不能被“看车”工具规则抢走。
        output = route_l0("看第二辆车配置怎么样")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("current_car_id", output.missing_slots)
        validate(output)

    def test_detail_dimension_word_with_reference_routes_to_detail(self):
        # 车引用和油耗维度同时出现时应按具体车辆详情处理。
        output = route_l0("第二辆油耗怎么样")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "detail")
        validate(output)

    def test_pure_book_viewing_still_routes_to_tool_call(self):
        # 只有预约动作而没有详情维度词时,仍应进入 tool_call。
        output = route_l0("帮我预约明天下午看第二辆车")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "tool_call")
        self.assertEqual(output.action, "book_viewing")
        validate(output)

    def test_compare_single_reference_is_clarified(self):
        # compare 只有一个车引用时不得进入执行节点。
        output = route_l0("对比一下第一辆")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "compare")
        self.assertEqual(output.next_node, "clarify")
        self.assertTrue(output.need_clarify)
        self.assertIn("car_ref_2", output.missing_slots)
        validate(output)

    def test_compare_single_reference_with_recommendation_context_is_clarified(self):
        # 上下文也只有一辆车时,不能凭空补出第二辆对比对象。
        output = route_l0(
            "对比一下第一辆",
            current_slots={"recommendations": [{"car": {"id": "car_001"}}]},
        )
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "compare")
        self.assertEqual(output.next_node, "clarify")
        self.assertTrue(output.need_clarify)
        self.assertIn("car_ref_2", output.missing_slots)
        validate(output)

    def test_compare_two_references_routes_to_compare(self):
        # 两个明确引用且上下文有双车时,compare 可直接执行。
        output = route_l0(
            "对比第一辆和第二辆",
            current_slots={
                "recommendations": [
                    {"car": {"id": "car_001"}},
                    {"car": {"id": "car_002"}},
                ]
            },
        )
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "compare")
        self.assertEqual(output.next_node, "compare")
        self.assertFalse(output.need_clarify)
        self.assertEqual(output.missing_slots, [])
        validate(output)

    def test_recommend_without_critical_slots_clarifies(self):
        # 约束: 泛泛想买车不能直接推荐,必须先追问关键需求。
        output = route_l0("想买车请问有什么好的推荐吗")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.next_node, "clarify")
        self.assertTrue(output.need_clarify)
        self.assertIn("budget_max", output.missing_slots)
        validate(output)

    def test_recommend_with_critical_slots_routes_to_recommend(self):
        # 约束: 预算/用途/车型齐全时,L0 可以直达推荐。
        output = route_l0("帮我推荐一辆15万以内家用SUV")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.next_node, "recommend")
        self.assertEqual(output.slots["budget_max"], 150000)
        self.assertEqual(output.slots["usage"], "家用")
        self.assertEqual(output.slots["car_type"], "SUV")
        self.assertFalse(output.need_clarify)
        validate(output)

    def test_recommend_extracts_chinese_budget(self):
        # 预算存在但用途/车型缺失时,必须继续需求引导。
        output = route_l0("我有十五万，想买辆车，有什么推荐吗")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.slots["budget_max"], 150000)
        self.assertEqual(output.next_node, "clarify")
        self.assertEqual(output.missing_slots, ["usage", "car_type"])
        self.assertTrue(output.need_clarify)
        self.assertIn("用途", output.clarify_question)
        validate(output)

    def test_standalone_budget_answer_routes_to_recommend(self):
        # 澄清后的纯预算回答必须由 L0 离线接住,不能依赖 L2 网络。
        output = route_l0("16万左右吧")

        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.next_node, "clarify")
        self.assertEqual(output.slots["budget_max"], 160000)
        self.assertEqual(output.missing_slots, ["usage", "car_type"])
        self.assertTrue(output.need_clarify)
        validate(output)

    def test_standalone_budget_range_uses_upper_bound(self):
        # 预算区间取上限作为 budget_max。
        output = route_l0("10-15万")

        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.slots["budget_max"], 150000)
        validate(output)

    def test_finance_question_with_amount_is_not_standalone_budget(self):
        # 带首付/利息语义的金额问题不是预算槽位回答。
        output = route_l0("首付16万利息多少")

        self.assertTrue(output is None or output.intent != "recommend")

    def test_detail_reference_takes_priority_over_knowledge_keyword(self):
        # 具体车源的质保问题属于 detail,不能被通用 knowledge 关键词抢走。
        output = route_l0("这辆还有质保吗")

        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("current_car_id", output.missing_slots)
        validate(output)

    def test_detail_decision_is_marked_complex(self):
        # 值不值/能买吗等决策类 detail 必须标记 is_complex。
        output = route_l0("这车值不值")

        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "detail")
        self.assertTrue(output.is_complex)
        self.assertEqual(output.next_node, "clarify")
        validate(output)

    def test_knowledge_policy_question_routes_to_rag_from_eval_query(self):
        # 约束: 明显政策知识问题可由 L0 高置信直达 RAG,避免依赖 L2 网络。
        query = _query_by_category("knowledge")
        output = route_l0(query)
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "knowledge")
        self.assertEqual(output.next_node, "rag")
        validate(output)

    def test_out_of_scope_returns_none(self):
        # 约束: out_of_scope 不在 L0 判,交给 L1/L2 默认规则。
        query = _query_by_category("pure_out_of_scope")
        self.assertIsNone(route_l0(query))

    def test_recommend_full_slots_returns_none_or_recommend(self):
        # 约束: recommend L0 不强制覆盖;若命中,必须是合法 RouterOutput。
        query = _query_by_category("recommend_full_slots")
        output = route_l0(query)
        if output is not None:
            self.assertEqual(output.intent, "recommend")
            self.assertEqual(output.next_node, "recommend")
        self._assert_valid_if_hit(output)

    def test_business_chitchat_examples_are_not_chitchat(self):
        # 约束: 寒暄+业务不能被误判为纯寒暄。
        for query in ("感谢,帮我找个10万以内练手车", "哈喽,新能源二手车电池怎么看"):
            output = route_l0(query)
            self.assertFalse(output is not None and output.intent == "chitchat")

    def test_out_of_scope_examples_do_not_hit_detail_or_compare(self):
        # 约束: 领域外口语不能被 detail/compare 宽正则误命中。
        for query in ("今天股票还能买吗", "晚上吃什么比较好"):
            output = route_l0(query)
            self.assertIsNone(output)

    def test_compare_with_choice_pattern_returns_compare(self):
        # 约束: A 跟 B 怎么选属于 compare,不应被 recommend 抢走。
        output = route_l0("雅阁跟凯美瑞家用怎么选")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "compare")
        validate(output)

    def test_compare_two_cars_difference_beats_knowledge_dimension(self):
        # 两车某项差多少属于 compare,不能因“油耗”等维度词被判为 knowledge。
        output = route_l0("这两台车油耗差多少")
        self.assertIsNotNone(output)
        self.assertEqual(output.intent, "compare")
        validate(output)

    def test_multi_intent_examples_return_none(self):
        # 约束: 多意图信号前置检查,不能被 L0 单意图吞掉。
        for query in ("15万SUV,过户麻烦吗", "帮我推荐车,顺便对比第一辆和第二辆", "这车值不值,质保还有吗"):
            self.assertIsNone(route_l0(query))

    def test_short_answer_strips_verb_tail_words(self):
        """'X的话'/'X也行'/'X也可以' 这类尾缀变体应被 L0 离线识别。"""
        current_slots = {
            "budget_max": 160000,
            "last_intent": "recommend",
            "missing_slots": ["usage", "car_type"],
        }
        cases = [
            ("SUV的话", "car_type", "SUV"),
            ("轿车也行", "car_type", "轿车"),
            ("MPV也可以", "car_type", "MPV"),
            ("商务接待也可以", "usage", "商务"),
            ("家用吧", "usage", "家用"),
            ("通勤就行", "usage", "通勤"),
        ]

        for query, expected_slot_key, expected_slot_value in cases:
            with self.subTest(query=query):
                output = route_l0(query, current_slots=current_slots)
                self.assertIsNotNone(output, f"{query!r} 应被 L0 识别")
                self.assertEqual(output.intent, "recommend")
                self.assertEqual(
                    output.slots.get(expected_slot_key),
                    expected_slot_value,
                    f"{query!r} 期望 {expected_slot_key}={expected_slot_value}, 实际 {output.slots}",
                )

    def test_short_answer_does_not_strip_too_much(self):
        """中间含候选词的短句不应被误识别为车型槽位。"""
        current_slots = {
            "budget_max": 160000,
            "last_intent": "recommend",
            "missing_slots": ["usage", "car_type"],
        }

        output = route_l0("大家SUV话", current_slots=current_slots)

        if output is not None:
            self.assertNotEqual(output.slots.get("car_type"), "SUV")

if __name__ == "__main__":
    unittest.main()
