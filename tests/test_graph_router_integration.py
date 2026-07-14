"""Graph integration tests for the v1.2 router pipeline.

These tests cover node-level integration without running real LLM, RAG, Chroma,
or recommendation engines.
"""

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from graph.nodes import create_nodes
from graph.state import AgentState
from services.react_engine import ReActResult
from services.router_schema import RouterOutput, build_clarify, build_normal
from services.tools import TOOL_SPECS


class FakeChatEngine:
    def generate_clarify_question(self, missing_slots, turn_count):
        return "请补充信息"

    def format_recommendation_reply(self, cars, state):
        return "推荐结果"

    def generate_detail_reply(self, user_message, current_car_id):
        return f"详情:{current_car_id}"

    def generate_compare_reply(self, user_message, recommendations):
        return "对比结果"

    def generate_chitchat_reply(self, user_message):
        return "你好,我可以帮你看车。"


class FakeRecommendEngine:
    def recommend(self, preference):
        return []


class FakeReActEngine:
    def __init__(self, result=None, tools=None):
        self.result = result
        self.tools = tools or {}
        self.calls = []

    def run(self, query, history=None):
        self.calls.append({"query": query, "history": history})
        if self.result is None:
            raise AssertionError("ReActEngine 不应在 multi_intent 分支被调用")
        return self.result


class GraphRouterIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.chat_engine = FakeChatEngine()
        self.nodes = create_nodes(self.chat_engine, FakeRecommendEngine(), rag_engine=None)

    def test_extract_node_uses_router_pipeline_for_knowledge(self):
        # extract_node 应使用 route_intent 输出 stage,而不是旧 chat_engine 判意图链路。
        router_output = build_normal(
            intent="knowledge",
            slots={},
            next_node="rag",
            confidence=0.9,
        )
        state = {
            "messages": [HumanMessage(content="过户要什么证件")],
            "preference": {},
            "missing_slots": [],
            "stage": "needs",
        }

        with patch("graph.nodes.route_intent", return_value=router_output) as mocked_route:
            result = self.nodes["extract"](state)

        mocked_route.assert_called_once()
        self.assertIs(mocked_route.call_args.kwargs["llm_client"], self.chat_engine)
        self.assertEqual(result["stage"], "rag")
        self.assertEqual(result["router_output"]["intent"], "knowledge")
        self.assertEqual(result["original_query"], "过户要什么证件")
        self.assertEqual(result["resolved_query"], "过户要什么证件")
        self.assertEqual(result["intent"], "knowledge")
        self.assertEqual(result["confidence"], 0.9)
        self.assertEqual(result["slots"], {})
        self.assertFalse(result["is_complex"])
        self.assertEqual(result["last_intent"], "knowledge")
        self.assertEqual(result["turn_count"], 1)

    def test_extract_node_merges_router_slots_into_preference(self):
        # L2/L0 解析出的 slots 应合并到 state.preference,供现有推荐节点使用。
        router_output = build_normal(
            intent="recommend",
            slots={"budget_max": 150000, "usage": "家用"},
            next_node="recommend",
            confidence=0.9,
        )
        state = {
            "messages": [HumanMessage(content="推荐一辆车")],
            "preference": {"brand": "本田"},
            "missing_slots": [],
            "stage": "needs",
        }

        with patch("graph.nodes.route_intent", return_value=router_output):
            result = self.nodes["extract"](state)

        self.assertEqual(result["stage"], "recommend")
        self.assertEqual(result["preference"]["brand"], "本田")
        self.assertEqual(result["preference"]["budget_max"], 150000)
        self.assertEqual(result["preference"]["usage"], "家用")

    def test_extract_node_keeps_operational_slots_out_of_preference(self):
        # 工具参数属于路由槽位,不能污染只供推荐引擎读取的 preference。
        router_output = RouterOutput(
            intent="tool_call",
            confidence=0.9,
            slots={
                "tool_name": "book_viewing",
                "car_ref": "第二辆",
                "car_id": "car_002",
                "missing_params": [],
            },
            missing_slots=[],
            next_node="tool",
        )
        state = {
            "messages": [HumanMessage(content="明天下午预约看第二辆")],
            "preference": {"brand": "本田"},
            "missing_slots": [],
            "stage": "needs",
        }

        with patch("graph.nodes.route_intent", return_value=router_output):
            result = self.nodes["extract"](state)

        self.assertEqual(result["preference"], {"brand": "本田"})
        self.assertEqual(result["slots"]["tool_name"], "book_viewing")
        self.assertEqual(result["slot_memory"]["car_id"], "car_002")
        self.assertEqual(result["current_car_id"], "car_002")

    def test_extract_node_preserves_clarify_output(self):
        # L3 澄清输出应进入 graph 的 clarify 节点,并保留问题和选项。
        router_output = build_clarify(
            intent="recommend",
            missing_slots=["budget_max"],
            question="方便告诉我预算上限吗?",
            options=["10万以内", "10-15万"],
        )
        state = {
            "messages": [HumanMessage(content="推荐一辆车")],
            "preference": {},
            "missing_slots": [],
            "stage": "needs",
        }

        with patch("graph.nodes.route_intent", return_value=router_output):
            result = self.nodes["extract"](state)

        self.assertEqual(result["stage"], "clarify")
        self.assertEqual(result["missing_slots"], ["budget_max"])
        self.assertEqual(result["clarify_question"], "方便告诉我预算上限吗?")
        self.assertEqual(result["clarify_options"], ["10万以内", "10-15万"])

    def test_extract_node_maps_tool_and_react_to_react(self):
        # tool 与 react 路由都必须进入已接入的 react_node。
        for next_node in ["tool", "react"]:
            with self.subTest(next_node=next_node):
                router_output = RouterOutput(
                    intent="tool_call" if next_node == "tool" else "multi_intent",
                    confidence=0.9,
                    slots={"tool_name": "book_viewing"} if next_node == "tool" else {},
                    next_node=next_node,
                )
                state = {
                    "messages": [HumanMessage(content="帮我处理")],
                    "preference": {},
                    "missing_slots": [],
                    "stage": "needs",
                }

                with patch("graph.nodes.route_intent", return_value=router_output):
                    result = self.nodes["extract"](state)

                self.assertEqual(result["stage"], "react")
                self.assertNotIn("route_confirmation", result["missing_slots"])

    def test_react_node_routes_tool_call_to_react_engine(self):
        # tool_call 必须走 agent ReAct 分支并把成功结果回复给用户。
        react_engine = FakeReActEngine(
            ReActResult(True, "预约已提交", [], total_tokens=20),
            tools=TOOL_SPECS,
        )
        nodes = create_nodes(
            self.chat_engine,
            FakeRecommendEngine(),
            rag_engine=None,
            react_engine=react_engine,
        )
        state = {
            "messages": [HumanMessage(content="帮我预约明天下午看第二辆车")],
            "resolved_query": "帮我预约明天下午看第二辆车",
            "intent": "tool_call",
            "router_output": {
                "intent": "tool_call",
                "slots": {
                    "tool_name": "book_viewing",
                    "car_id": "car_002",
                    "appointment_time": "明天下午",
                    "contact_phone": "13800000000",
                },
            },
            "stage": "react",
        }

        result = nodes["react"](state)

        self.assertEqual(result["stage"], "confirm")
        self.assertEqual(result["messages"][-1].content, "预约已提交")
        self.assertEqual(len(react_engine.calls), 1)
        self.assertIn("car_002", str(react_engine.calls[0]["history"]))

    def test_react_node_clarifies_l4_only_missing_tool_param(self):
        # 路由层未声明但 L4 schema 必填的手机号缺失时，必须澄清且不得调用 LLM。
        react_engine = FakeReActEngine(
            ReActResult(True, "不应执行", [], total_tokens=20),
            tools=TOOL_SPECS,
        )
        nodes = create_nodes(
            self.chat_engine,
            FakeRecommendEngine(),
            rag_engine=None,
            react_engine=react_engine,
        )
        state = {
            "messages": [HumanMessage(content="帮我预约明天下午看第二辆车")],
            "resolved_query": "帮我预约明天下午看第二辆车",
            "intent": "tool_call",
            "router_output": {
                "intent": "tool_call",
                "slots": {
                    "tool_name": "book_viewing",
                    "car_id": "car_002",
                    "appointment_time": "明天下午",
                },
            },
            "stage": "react",
        }

        result = nodes["react"](state)

        self.assertEqual(result["stage"], "clarify")
        self.assertIn("contact_phone", result["missing_slots"])
        self.assertEqual(react_engine.calls, [])

    def test_router_to_react_clarifies_l4_tool_schema_gap(self):
        # 端到端覆盖 L0 参数齐全判定与 L4 更严格 schema 之间的安全衔接。
        react_engine = FakeReActEngine(tools=TOOL_SPECS)
        nodes = create_nodes(
            self.chat_engine,
            FakeRecommendEngine(),
            rag_engine=None,
            react_engine=react_engine,
        )
        state = {
            "messages": [HumanMessage(content="帮我预约明天下午看第二辆车")],
            "preference": {},
            "recommendations": [
                {"car": {"id": "car_001"}},
                {"car": {"id": "car_002"}},
            ],
            "missing_slots": [],
            "stage": "needs",
        }

        extracted = nodes["extract"](state)
        result = nodes["react"](extracted)

        self.assertEqual(extracted["stage"], "react")
        self.assertEqual(result["stage"], "clarify")
        self.assertEqual(result["missing_slots"], ["contact_phone"])
        self.assertEqual(react_engine.calls, [])

    def test_react_node_routes_multi_intent_to_serial_planner(self):
        # multi_intent 必须走 planner-executor，不能混用 agent ReAct。
        react_engine = FakeReActEngine()
        nodes = create_nodes(
            self.chat_engine,
            FakeRecommendEngine(),
            rag_engine=None,
            react_engine=react_engine,
        )
        state = {
            "messages": [HumanMessage(content="推荐一辆车，顺便说说过户")],
            "intent": "multi_intent",
            "router_output": {
                "intent": "multi_intent",
                "slots": {
                    "sub_intents": ["recommend", "knowledge"],
                    "budget_max": 150000,
                    "usage": "家用",
                    "car_type": "SUV",
                },
            },
            "preference": {"budget_max": 150000, "usage": "家用", "car_type": "SUV"},
            "missing_slots": [],
            "stage": "react",
        }

        result = nodes["react"](state)

        self.assertEqual(result["stage"], "confirm")
        self.assertIn("推荐结果", result["messages"][-1].content)
        self.assertEqual(react_engine.calls, [])

    def test_react_node_failure_degrades_to_clarification(self):
        # L4 熔断必须在节点内安全降级，并把原因带入澄清回复。
        react_engine = FakeReActEngine(
            ReActResult(False, "", [], total_tokens=50, aborted_reason="MAX_STEPS")
        )
        nodes = create_nodes(
            self.chat_engine,
            FakeRecommendEngine(),
            rag_engine=None,
            react_engine=react_engine,
        )
        state = {
            "messages": [HumanMessage(content="帮我预约")],
            "intent": "tool_call",
            "router_output": {"intent": "tool_call", "slots": {}},
            "stage": "react",
        }

        result = nodes["react"](state)

        self.assertEqual(result["stage"], "clarify")
        self.assertIn("MAX_STEPS", result["messages"][-1].content)
        self.assertIn("MAX_STEPS", result["clarify_question"])

    def test_agent_state_declares_v12_routing_fields(self):
        # AgentState 必须声明 v1.2 §4 的路由、多车上下文和槽位记忆字段。
        expected_fields = {
            "original_query",
            "resolved_query",
            "intent",
            "confidence",
            "slots",
            "is_complex",
            "recommendation_ids",
            "selected_car_ids",
            "last_compare_ids",
            "slot_memory",
            "last_intent",
            "last_rag_answer",
        }

        self.assertTrue(expected_fields.issubset(AgentState.__annotations__))

    def test_clarify_node_returns_question_and_options(self):
        # clarify 节点应把 L3 问题和选项作为 AIMessage 返回。
        state = {
            "messages": [HumanMessage(content="推荐一辆车")],
            "clarify_question": "方便告诉我预算上限吗?",
            "clarify_options": ["10万以内", "10-15万"],
            "stage": "clarify",
        }

        result = self.nodes["clarify"](state)

        self.assertEqual(result["stage"], "needs")
        self.assertIsInstance(result["messages"][-1], AIMessage)
        self.assertIn("方便告诉我预算上限吗?", result["messages"][-1].content)
        self.assertIn("- 10万以内", result["messages"][-1].content)

    def test_extract_node_passes_continue_context_to_route_intent(self):
        # extract_node 必须把 last_intent/missing_slots/slot_memory 透传给
        # route_intent,使 L0 能识别短回答并完成多轮槽位续接。
        router_output = build_normal(
            intent="recommend",
            slots={"budget_max": 160000, "usage": "家用"},
            next_node="clarify",
            confidence=0.9,
        )
        router_output.missing_slots = ["car_type"]
        state = {
            "messages": [HumanMessage(content="SUV")],
            "preference": {"budget_max": 160000, "usage": "家用"},
            "slot_memory": {"budget_max": 160000, "usage": "家用"},
            "missing_slots": ["car_type"],
            "last_intent": "recommend",
            "stage": "clarify",
        }

        with patch("graph.nodes.route_intent", return_value=router_output) as mocked_route:
            self.nodes["extract"](state)

        passed_slots = mocked_route.call_args.kwargs["current_slots"]
        self.assertEqual(passed_slots["last_intent"], "recommend")
        self.assertEqual(passed_slots["missing_slots"], ["car_type"])
        self.assertEqual(passed_slots["budget_max"], 160000)
        self.assertEqual(passed_slots["usage"], "家用")
        self.assertIn("recommendations", passed_slots)
        self.assertIn("current_car_id", passed_slots)

    def test_extract_node_passes_l1_service_to_router_pipeline(self):
        # graph 创建的 L1 单例必须原样传入 pipeline,不能在每次请求中重复初始化。
        l1_service = object()
        nodes = create_nodes(
            self.chat_engine,
            FakeRecommendEngine(),
            rag_engine=None,
            l1_service=l1_service,
        )
        router_output = build_normal(
            intent="knowledge",
            slots={},
            next_node="rag",
            confidence=0.9,
        )
        state = {
            "messages": [HumanMessage(content="二手车有什么门道")],
            "preference": {},
            "missing_slots": [],
            "stage": "needs",
        }

        with patch("graph.nodes.route_intent", return_value=router_output) as mocked_route:
            nodes["extract"](state)

        self.assertIs(mocked_route.call_args.kwargs["l1_service"], l1_service)

    def test_extract_node_keeps_control_fields_out_of_preference(self):
        # 控制字段 last_intent/missing_slots 不得污染 preference。
        router_output = build_normal(
            intent="recommend",
            slots={"budget_max": 160000, "car_type": "SUV"},
            next_node="recommend",
            confidence=0.9,
        )
        state = {
            "messages": [HumanMessage(content="SUV")],
            "preference": {"budget_max": 160000, "usage": "家用"},
            "slot_memory": {"budget_max": 160000, "usage": "家用"},
            "missing_slots": ["car_type"],
            "last_intent": "recommend",
            "stage": "clarify",
        }

        with patch("graph.nodes.route_intent", return_value=router_output):
            result = self.nodes["extract"](state)

        self.assertNotIn("last_intent", result["preference"])
        self.assertNotIn("missing_slots", result["preference"])
        self.assertEqual(result["preference"]["budget_max"], 160000)
        self.assertEqual(result["preference"]["usage"], "家用")
        self.assertEqual(result["preference"]["car_type"], "SUV")


if __name__ == "__main__":
    unittest.main()
