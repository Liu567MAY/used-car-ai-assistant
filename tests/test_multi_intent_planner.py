"""Unit tests for the multi-intent serial planner-executor."""

import unittest

from services.multi_intent_planner import execute_plan, plan_sub_intents
from services.router_schema import RouterOutput


class MultiIntentPlannerTests(unittest.TestCase):
    def test_plan_sub_intents_from_router_output(self):
        # L2 的 sub_intents 顺序和分意图槽位必须原样进入执行计划。
        executors = {"recommend": object(), "knowledge": object()}
        output = RouterOutput(
            intent="multi_intent",
            slots={
                "sub_intents": ["recommend", "knowledge"],
                "budget_max": 150000,
                "sub_intent_slots": {"knowledge": {"topic": "过户"}},
            },
        )

        plan = plan_sub_intents(output, executors=executors)

        self.assertEqual([item.intent for item in plan], ["recommend", "knowledge"])
        self.assertEqual(plan[0].slots["budget_max"], 150000)
        self.assertEqual(plan[1].slots["topic"], "过户")
        self.assertIs(plan[0].executor, executors["recommend"])

    def test_execute_plan_serial_merge(self):
        # 子意图必须串行执行，后一项能读到前一项的状态更新并合并答案。
        calls = []

        def recommend(slots, state):
            calls.append("recommend")
            return {
                "success": True,
                "answer": "推荐结果",
                "state_updates": {"current_car_id": "car_001"},
            }

        def knowledge(slots, state):
            calls.append("knowledge")
            self.assertEqual(state["current_car_id"], "car_001")
            return {"success": True, "answer": "过户说明", "state_updates": {}}

        output = RouterOutput(
            intent="multi_intent",
            slots={"sub_intents": ["recommend", "knowledge"]},
        )
        plan = plan_sub_intents(
            output,
            executors={"recommend": recommend, "knowledge": knowledge},
        )

        result = execute_plan(plan, {"session_id": "s1"})

        self.assertTrue(result["success"])
        self.assertEqual(calls, ["recommend", "knowledge"])
        self.assertEqual(result["answer"], "推荐结果\n过户说明")
        self.assertEqual(result["state_updates"]["current_car_id"], "car_001")

    def test_execute_plan_partial_failure(self):
        # 中间失败后必须停止，返回已成功结果和明确失败原因。
        calls = []

        def first(slots, state):
            calls.append("first")
            return {"success": True, "answer": "第一项完成", "state_updates": {}}

        def second(slots, state):
            calls.append("second")
            return {"success": False, "answer": "", "error": "知识库不可用"}

        def third(slots, state):
            calls.append("third")
            return {"success": True, "answer": "不应执行"}

        output = RouterOutput(
            intent="multi_intent",
            slots={"sub_intents": ["recommend", "knowledge", "detail"]},
        )
        plan = plan_sub_intents(
            output,
            executors={"recommend": first, "knowledge": second, "detail": third},
        )

        result = execute_plan(plan, {})

        self.assertFalse(result["success"])
        self.assertEqual(calls, ["first", "second"])
        self.assertEqual(result["answer"], "第一项完成")
        self.assertEqual(len(result["results"]), 2)
        self.assertIn("知识库不可用", result["failure_reason"])


if __name__ == "__main__":
    unittest.main()
