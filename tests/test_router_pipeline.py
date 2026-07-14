"""Unified router pipeline tests.

These tests verify orchestration only. L0/L2/L3 behavior is covered in their
own unit tests; here we assert the layers are connected in the right order.
"""

import json
import unittest
from unittest.mock import patch

from services.router_pipeline import route_intent
from services.router_schema import RouterOutput, validate


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = 0
        self.last_prompt = ""

    def invoke(self, prompt):
        self.calls += 1
        self.last_prompt = prompt
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


class RaisingClient:
    calls = 0

    def invoke(self, prompt):
        self.calls += 1
        raise AssertionError("L2 should not be called on L0 hit")


def _json_payload(intent, *, confidence=0.9, slots=None, missing_slots=None, **extra):
    data = {
        "intent": intent,
        "confidence": confidence,
        "slots": slots or {},
        "missing_slots": missing_slots or [],
    }
    data.update(extra)
    return json.dumps(data, ensure_ascii=False)


class RouterPipelineTests(unittest.TestCase):
    def _assert_valid(self, output: RouterOutput) -> None:
        validate(output)

    def test_l0_chitchat_hit_does_not_call_l2(self):
        # L0 命中纯寒暄时直接返回,不能浪费 LLM 调用。
        client = RaisingClient()
        output = route_intent("你好", llm_client=client)

        self.assertEqual(output.intent, "chitchat")
        self.assertEqual(output.next_node, "chitchat")
        self.assertEqual(client.calls, 0)
        self._assert_valid(output)

    def test_budget_followup_stays_offline_when_l2_is_unavailable(self):
        # 预算澄清回答必须由 L0 接住,并继续询问用途/车型。
        client = FakeClient(RuntimeError("network unavailable"))
        output = route_intent("16万左右吧", llm_client=client)

        self.assertEqual(client.calls, 0)
        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.next_node, "clarify")
        self.assertEqual(output.slots["budget_max"], 160000)
        self.assertEqual(output.missing_slots, ["usage", "car_type"])
        self.assertIn("用途", output.clarify_question)
        self._assert_valid(output)

    def test_recommendation_requirements_continue_across_three_offline_turns(self):
        # 预算→用途→车型三轮短回答均由 L0 续接,收齐后才推荐。
        client = FakeClient(RuntimeError("network unavailable"))

        budget = route_intent("我有16万想买辆车有什么推荐吗", llm_client=client)
        usage = route_intent(
            "家用",
            llm_client=client,
            current_slots={
                **budget.slots,
                "last_intent": "recommend",
                "missing_slots": budget.missing_slots,
            },
        )
        car_type = route_intent(
            "SUV",
            llm_client=client,
            current_slots={
                **usage.slots,
                "last_intent": "recommend",
                "missing_slots": usage.missing_slots,
            },
        )

        self.assertEqual(client.calls, 0)
        self.assertEqual(budget.missing_slots, ["usage", "car_type"])
        self.assertEqual(usage.slots["usage"], "家用")
        self.assertEqual(usage.missing_slots, ["car_type"])
        self.assertIn("车型", usage.clarify_question)
        self.assertEqual(car_type.next_node, "recommend")
        self.assertEqual(
            car_type.slots,
            {"budget_max": 160000, "usage": "家用", "car_type": "SUV"},
        )
        self._assert_valid(car_type)

    def test_l0_compare_hit_does_not_call_l2(self):
        # L0 能判定的明确 compare 不应进入 L2。
        client = RaisingClient()
        output = route_intent("对比思域和迈腾", llm_client=client)

        self.assertEqual(output.intent, "compare")
        self.assertEqual(output.next_node, "compare")
        self.assertEqual(client.calls, 0)
        self._assert_valid(output)

    def test_l0_detail_without_car_id_is_clarified(self):
        # 回归: "这辆车配置怎么样" 不能直接进入 detail 并输出 ID None。
        client = RaisingClient()
        output = route_intent("这辆车配置怎么样", llm_client=client)

        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "clarify")
        self.assertTrue(output.need_clarify)
        self.assertIn("current_car_id", output.missing_slots)
        self.assertIn("哪一辆车", output.clarify_question)
        self.assertEqual(client.calls, 0)
        self._assert_valid(output)

    def test_knowledge_policy_question_does_not_depend_on_l2(self):
        # 回归: 过户/证件类知识问题应直达 rag,不能因 L2 网络失败变 unknown。
        client = RaisingClient()
        output = route_intent("过户需要哪些证件", llm_client=client)

        self.assertEqual(output.intent, "knowledge")
        self.assertEqual(output.next_node, "rag")
        self.assertEqual(client.calls, 0)
        self._assert_valid(output)

    def test_l0_detail_with_current_car_context_routes_to_detail(self):
        # 有上下文车源 ID 时,"这辆车" 可以直达 detail,不能固定澄清。
        client = RaisingClient()
        output = route_intent(
            "这辆车配置怎么样",
            llm_client=client,
            current_slots={"current_car_id": "car_001"},
        )

        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "detail")
        self.assertFalse(output.need_clarify)
        self.assertEqual(output.slots["current_car_id"], "car_001")
        self.assertEqual(client.calls, 0)
        self._assert_valid(output)

    def test_l0_detail_with_recommendation_context_routes_to_selected_car(self):
        # 推荐列表存在时,"第二辆车" 应解析到第二个推荐车源 ID。
        client = RaisingClient()
        output = route_intent(
            "第二辆车配置怎么样",
            llm_client=client,
            current_slots={"recommendations": [{"car": {"id": "car_001"}}, {"car": {"id": "car_002"}}]},
        )

        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "detail")
        self.assertEqual(output.slots["current_car_id"], "car_002")
        self.assertEqual(client.calls, 0)
        self._assert_valid(output)

    def test_l0_tool_call_routes_to_l4_with_complete_context(self):
        # 工具参数齐全时保留上下文并交给图中的 L4 react_node。
        client = RaisingClient()
        output = route_intent(
            "帮我预约明天下午看第二辆车",
            llm_client=client,
            current_slots={
                "recommendations": [
                    {"car": {"id": "car_001"}},
                    {"car": {"id": "car_002"}},
                ]
            },
        )

        self.assertEqual(output.intent, "tool_call")
        self.assertEqual(output.next_node, "tool")
        self.assertFalse(output.need_clarify)
        self.assertEqual(output.slots["car_ref"], "第二辆")
        self.assertEqual(output.slots["car_id"], "car_002")
        self.assertEqual(output.slots["appointment_time"], "明天下午")
        self.assertEqual(output.slots["missing_params"], [])
        self.assertEqual(output.missing_slots, [])
        self.assertEqual(client.calls, 0)
        self._assert_valid(output)

    def test_out_of_range_car_reference_is_clarified(self):
        # 只有一辆推荐时询问第二辆必须澄清,不能静默回退到第一辆。
        client = RaisingClient()
        output = route_intent(
            "第二辆车配置怎么样",
            llm_client=client,
            current_slots={"recommendations": [{"car": {"id": "car_001"}}]},
        )

        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "clarify")
        self.assertIsNone(output.slots["current_car_id"])
        self.assertIn("current_car_id", output.missing_slots)
        self._assert_valid(output)

    def test_detail_decision_with_context_routes_to_react(self):
        # 决策类 detail 有车源后应保留复杂标记并直达 L4。
        client = RaisingClient()
        output = route_intent(
            "这车值不值",
            llm_client=client,
            current_slots={"current_car_id": "car_001"},
        )

        self.assertEqual(output.intent, "detail")
        self.assertTrue(output.is_complex)
        self.assertEqual(output.slots["current_car_id"], "car_001")
        self.assertEqual(output.next_node, "react")
        self.assertFalse(output.need_clarify)
        self._assert_valid(output)

    def test_detail_reference_beats_knowledge_keyword(self):
        # 具体车辆质保问题必须走 detail,不能被 knowledge 规则抢走。
        client = RaisingClient()
        output = route_intent(
            "这辆还有质保吗",
            llm_client=client,
            current_slots={"current_car_id": "car_001"},
        )

        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "detail")
        self.assertEqual(output.slots["current_car_id"], "car_001")
        self._assert_valid(output)

    def test_l0_miss_routes_to_l2_knowledge(self):
        # L0 未命中的知识问答进入 L2,最终路由到 rag。
        client = FakeClient(_json_payload("knowledge"))
        output = route_intent("这方面有什么门道", llm_client=client)

        self.assertEqual(client.calls, 1)
        self.assertEqual(output.intent, "knowledge")
        self.assertEqual(output.next_node, "rag")
        self._assert_valid(output)

    def test_l2_missing_budget_is_finalized_by_l3(self):
        # L2 判出 recommend 缺预算时,统一入口最终返回 L3 澄清输出。
        client = FakeClient(
            _json_payload(
                "recommend",
                slots={"usage": "家用", "car_type": "SUV", "budget_max": None},
                missing_slots=["budget_max"],
            )
        )
        output = route_intent("想先看看合适的选择", llm_client=client)

        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.next_node, "clarify")
        self.assertTrue(output.need_clarify)
        self.assertIn("预算", output.clarify_question)
        self._assert_valid(output)

    def test_l2_detail_missing_car_is_clarified(self):
        # detail 缺 current_car_id 时,最终不允许进入 detail 节点。
        client = FakeClient(
            _json_payload("detail", slots={"car_ref": "这车"})
        )
        output = route_intent("具体情况继续说说", llm_client=client)

        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("current_car_id", output.missing_slots)
        self._assert_valid(output)

    def test_l2_exception_falls_back_to_unknown_clarify(self):
        # L2 异常必须通过统一入口安全降级为 unknown clarify。
        client = FakeClient(RuntimeError("boom"))
        output = route_intent("我想进一步了解一下", llm_client=client)

        self.assertEqual(output.intent, "unknown")
        self.assertEqual(output.next_node, "clarify")
        self.assertTrue(output.need_clarify)
        self.assertIn("LLM_FAILURE", output.failure_reason)
        self._assert_valid(output)

    def test_l2_fallback_clarification_is_not_normalized_twice(self):
        # route_l2 已产出完整 L3 时,pipeline 不应再次调用 build_clarification。
        client = FakeClient(RuntimeError("boom"))
        with patch("services.router_pipeline.build_clarification") as mocked_build:
            output = route_intent("我想进一步了解一下", llm_client=client)

        mocked_build.assert_not_called()
        self.assertEqual(output.intent, "unknown")
        self.assertEqual(output.next_node, "clarify")
        self._assert_valid(output)

    def test_history_and_current_slots_are_passed_to_l2(self):
        # pipeline 必须把 history/current_slots 透传给 L2 prompt。
        client = FakeClient(
            _json_payload("detail", slots={"car_ref": "这车"})
        )
        output = route_intent(
            "接着说说具体情况",
            llm_client=client,
            history=[{"role": "user", "content": "上一轮推荐了第一辆"}],
            current_slots={"current_car_id": "car_001"},
        )

        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "detail")
        self.assertEqual(output.slots["current_car_id"], "car_001")
        self.assertIn("上一轮推荐了第一辆", client.last_prompt)
        self.assertIn("car_001", client.last_prompt)
        self._assert_valid(output)

    def test_all_final_outputs_are_validated(self):
        # 完整槽位 recommend 经过 pipeline 后仍应满足 RouterOutput 契约。
        client = FakeClient(
            _json_payload(
                "recommend",
                slots={"budget_max": 150000, "usage": "家用", "car_type": "SUV"},
            )
        )
        output = route_intent("给我一个选择方案", llm_client=client)

        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.next_node, "recommend")
        self.assertFalse(output.need_clarify)
        self._assert_valid(output)


if __name__ == "__main__":
    unittest.main()
