"""L2 LLM intent router tests using injected fake clients only."""

import json
import os
import unittest
from unittest.mock import patch

from services.router_l2 import route_l2
from services.router_schema import RouterOutput, validate


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.last_prompt = ""

    def invoke(self, prompt):
        self.last_prompt = prompt
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


class FalseyFakeClient(FakeClient):
    def __bool__(self):
        return False


class ContentResponse:
    def __init__(self, content):
        self.content = content


def _payload(intent, *, confidence=0.9, slots=None, missing_slots=None, **extra):
    data = {
        "intent": intent,
        "confidence": confidence,
        "slots": slots or {},
        "missing_slots": missing_slots or [],
    }
    data.update(extra)
    return data


def _json_payload(intent, **kwargs):
    return json.dumps(_payload(intent, **kwargs), ensure_ascii=False)


class RouterL2Tests(unittest.TestCase):
    def _assert_valid(self, output: RouterOutput) -> None:
        validate(output)

    def test_valid_knowledge_json_routes_to_rag(self):
        # 有效 knowledge JSON 必须进入 rag 节点。
        output = route_l2(
            "过户要什么证件",
            llm_client=FakeClient(_json_payload("knowledge")),
        )

        self.assertEqual(output.intent, "knowledge")
        self.assertEqual(output.next_node, "rag")
        self.assertEqual(output.route_layer, "L2")
        self._assert_valid(output)

    def test_valid_recommend_with_complete_slots_routes_to_recommend(self):
        # recommend 三个关键槽位齐全时不应触发澄清。
        output = route_l2(
            "15万家用SUV",
            llm_client=FakeClient(
                _json_payload(
                    "recommend",
                    slots={"budget_max": 150000, "usage": "家用", "car_type": "SUV"},
                )
            ),
        )

        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.next_node, "recommend")
        self.assertFalse(output.need_clarify)
        self._assert_valid(output)

    def test_recommend_with_budget_only_clarifies_usage_and_car_type(self):
        # 新需求引导策略:预算存在时仍需收集 usage/car_type。
        output = route_l2(
            "预算15万,先看看",
            llm_client=FakeClient(
                _json_payload("recommend", slots={"budget_max": 150000})
            ),
        )

        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.next_node, "clarify")
        self.assertTrue(output.need_clarify)
        self.assertEqual(output.missing_slots, ["usage", "car_type"])
        self.assertIn("用途", output.clarify_question)
        self._assert_valid(output)

    def test_recommend_string_budget_is_normalized(self):
        # L2 返回 "15万" 时必须归一化为 int,避免推荐引擎比较时报错。
        output = route_l2(
            "suv",
            llm_client=FakeClient(
                _json_payload(
                    "recommend",
                    slots={"budget_max": "15万", "usage": "商务", "car_type": "SUV"},
                )
            ),
            current_slots={"budget_max": 150000, "usage": "商务"},
        )

        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.next_node, "recommend")
        self.assertEqual(output.slots["budget_max"], 150000)
        self._assert_valid(output)

    def test_recommend_missing_budget_enters_l3(self):
        # recommend 缺 budget_max 时保留业务意图并由 L3 询问预算。
        output = route_l2(
            "帮我找辆家用SUV",
            llm_client=FakeClient(
                _json_payload(
                    "recommend",
                    slots={"usage": "家用", "car_type": "SUV"},
                    missing_slots=["budget_max"],
                )
            ),
        )

        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.next_node, "clarify")
        self.assertTrue(output.need_clarify)
        self.assertIn("budget_max", output.missing_slots)
        self.assertIn("预算", output.clarify_question)
        self._assert_valid(output)

    def test_detail_missing_current_car_id_enters_l3(self):
        # detail 缺 current_car_id 时禁止进入 detail 执行节点。
        output = route_l2(
            "这车值不值",
            llm_client=FakeClient(
                _json_payload("detail", slots={"car_ref": "这车"}, is_complex=True)
            ),
        )

        self.assertEqual(output.intent, "detail")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("current_car_id", output.missing_slots)
        self._assert_valid(output)

    def test_compare_missing_second_car_enters_l3(self):
        # compare 缺 car_ref_2 时由 L3 询问第二个对比对象。
        output = route_l2(
            "拿第一辆对比一下",
            llm_client=FakeClient(
                _json_payload("compare", slots={"car_ref_1": "第一辆"})
            ),
        )

        self.assertEqual(output.intent, "compare")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("car_ref_2", output.missing_slots)
        self.assertIn("哪一辆车", output.clarify_question)
        self._assert_valid(output)

    def test_tool_call_missing_time_syncs_missing_slots(self):
        # tool_call 的 missing_params 必须同步并由 L3 询问预约时间。
        slots = {
            "tool_name": "book_viewing",
            "car_ref": "第二辆",
            "car_id": "car_002",
            "appointment_time": None,
            "missing_params": ["appointment_time"],
        }
        output = route_l2(
            "帮我预约看第二辆",
            llm_client=FakeClient(_json_payload("tool_call", slots=slots)),
        )

        self.assertEqual(output.intent, "tool_call")
        self.assertEqual(output.action, "book_viewing")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("appointment_time", output.missing_slots)
        self.assertIn("什么时间", output.clarify_question)
        self._assert_valid(output)

    def test_complete_nested_tool_params_route_to_tool(self):
        # YAML 声明的 tool_params 结构必须兼容,并归一到扁平 slots。
        slots = {
            "tool_name": "book_viewing",
            "tool_params": {
                "car_ref": "第二辆",
                "car_id": "car_002",
                "appointment_time": "明天下午",
            },
            "missing_params": [],
        }
        output = route_l2(
            "帮我预约明天下午看第二辆",
            llm_client=FakeClient(_json_payload("tool_call", slots=slots)),
        )

        self.assertEqual(output.next_node, "tool")
        self.assertEqual(output.slots["car_ref"], "第二辆")
        self.assertEqual(output.slots["car_id"], "car_002")
        self.assertEqual(output.slots["appointment_time"], "明天下午")
        self.assertEqual(output.missing_slots, [])
        self._assert_valid(output)

    def test_stale_tool_missing_param_is_removed_when_value_exists(self):
        # 实际参数已填时,模型残留的 missing 声明不能继续触发澄清。
        slots = {
            "tool_name": "book_viewing",
            "car_ref": "第二辆",
            "car_id": "car_002",
            "appointment_time": "明天下午",
            "missing_params": ["appointment_time"],
        }
        output = route_l2(
            "帮我预约明天下午看第二辆",
            llm_client=FakeClient(
                _json_payload(
                    "tool_call",
                    slots=slots,
                    missing_slots=["appointment_time"],
                )
            ),
        )

        self.assertEqual(output.next_node, "tool")
        self.assertEqual(output.slots["missing_params"], [])
        self.assertEqual(output.missing_slots, [])
        self._assert_valid(output)

    def test_multi_intent_routes_to_react(self):
        # multi_intent 必须标记复杂并进入 react。
        output = route_l2(
            "15万SUV,过户麻烦吗",
            llm_client=FakeClient(
                _json_payload(
                    "multi_intent",
                    slots={"sub_intents": ["recommend", "knowledge"]},
                )
            ),
        )

        self.assertEqual(output.next_node, "react")
        self.assertTrue(output.is_complex)
        self._assert_valid(output)

    def test_chitchat_routes_to_chitchat(self):
        # 纯寒暄由 L2 判定后进入 chitchat。
        output = route_l2("辛苦了", llm_client=FakeClient(_json_payload("chitchat")))

        self.assertEqual(output.intent, "chitchat")
        self.assertEqual(output.next_node, "chitchat")
        self._assert_valid(output)

    def test_out_of_scope_routes_to_out_of_scope(self):
        # 领域外问题进入 out_of_scope 且不扩展 RouterOutput 字段。
        output = route_l2(
            "帮我写首诗",
            llm_client=FakeClient(_json_payload("out_of_scope")),
        )

        self.assertEqual(output.intent, "out_of_scope")
        self.assertEqual(output.next_node, "out_of_scope")
        self.assertNotIn("is_no_answer", RouterOutput.__dataclass_fields__)
        self._assert_valid(output)

    def test_low_confidence_falls_back_to_unknown_clarify(self):
        # confidence 低于 YAML l2_low 时不得猜测业务意图。
        output = route_l2(
            "我想看看",
            llm_client=FakeClient(_json_payload("recommend", confidence=0.3)),
        )

        self.assertEqual(output.intent, "unknown")
        self.assertEqual(output.confidence, 0.0)
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("LOW_CONFIDENCE", output.failure_reason)
        self._assert_valid(output)

    def test_confidence_at_yaml_threshold_is_accepted(self):
        # confidence 等于 YAML l2_low=0.6 时应接受,不能被硬编码 0.65 拒绝。
        output = route_l2(
            "政策信息",
            llm_client=FakeClient(_json_payload("knowledge", confidence=0.6)),
        )

        self.assertEqual(output.intent, "knowledge")
        self.assertEqual(output.next_node, "rag")
        self._assert_valid(output)

    def test_confidence_below_yaml_threshold_falls_back(self):
        # confidence 低于 YAML l2_low 边界时进入 unknown 澄清。
        output = route_l2(
            "政策信息",
            llm_client=FakeClient(_json_payload("knowledge", confidence=0.599)),
        )

        self.assertEqual(output.intent, "unknown")
        self.assertIn("LOW_CONFIDENCE", output.failure_reason)
        self._assert_valid(output)

    def test_llm_exception_falls_back_to_unknown_clarify(self):
        # LLM 调用异常必须安全降级为 unknown 澄清。
        output = route_l2("过户", llm_client=FakeClient(TimeoutError("timeout")))

        self.assertEqual(output.intent, "unknown")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("LLM_FAILURE", output.failure_reason)
        self._assert_valid(output)

    def test_invalid_json_falls_back_to_unknown_clarify(self):
        # 非法 JSON 必须进入 unknown,不能默认 recommend。
        output = route_l2("随便看看", llm_client=FakeClient("not-json"))

        self.assertEqual(output.intent, "unknown")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("PARSE_ERROR", output.failure_reason)
        self._assert_valid(output)

    def test_fenced_json_is_parsed(self):
        # Markdown json 代码块包裹的模型输出应能正常解析。
        raw = "```json\n" + _json_payload("knowledge") + "\n```"
        output = route_l2("过户流程", llm_client=FakeClient(raw))

        self.assertEqual(output.intent, "knowledge")
        self.assertEqual(output.next_node, "rag")
        self._assert_valid(output)

    def test_dict_response_is_parsed(self):
        # fake client 直接返回 dict 时无需字符串转换。
        output = route_l2(
            "过户流程",
            llm_client=FakeClient(_payload("knowledge")),
        )

        self.assertEqual(output.intent, "knowledge")
        self._assert_valid(output)

    def test_content_response_is_parsed(self):
        # 带 content 属性的 LangChain 风格响应应能正常解析。
        output = route_l2(
            "过户流程",
            llm_client=FakeClient(ContentResponse(_json_payload("knowledge"))),
        )

        self.assertEqual(output.intent, "knowledge")
        self._assert_valid(output)

    def test_invalid_intent_falls_back_to_unknown_clarify(self):
        # intent 不在动态枚举中时必须降级 unknown。
        output = route_l2(
            "过户流程",
            llm_client=FakeClient(_json_payload("bad_intent")),
        )

        self.assertEqual(output.intent, "unknown")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("INVALID_OUTPUT", output.failure_reason)
        self._assert_valid(output)

    def test_tool_call_string_missing_params_falls_back_to_unknown(self):
        # missing_params 为字符串时必须被捕获,不能拆成字符列表。
        slots = {
            "tool_name": "book_viewing",
            "car_ref": "第二辆",
            "car_id": "car_002",
            "missing_params": "appointment_time",
        }
        output = route_l2(
            "帮我预约看第二辆",
            llm_client=FakeClient(_json_payload("tool_call", slots=slots)),
        )

        self.assertEqual(output.intent, "unknown")
        self.assertEqual(output.next_node, "clarify")
        self._assert_valid(output)

    def test_current_slots_are_preserved_for_detail(self):
        # 已有 current_slots 应参与 L2 结果合并,避免丢失车源上下文。
        output = route_l2(
            "这车配置怎么样",
            llm_client=FakeClient(
                _json_payload("detail", slots={"car_ref": "这车"})
            ),
            current_slots={"current_car_id": "car_001"},
        )

        self.assertEqual(output.slots["current_car_id"], "car_001")
        self.assertEqual(output.next_node, "detail")
        self._assert_valid(output)

    def test_stale_detail_missing_slot_is_removed_after_context_merge(self):
        # current_slots 已补齐车源时,模型残留 missing_slots 必须被清除。
        output = route_l2(
            "这车配置怎么样",
            llm_client=FakeClient(
                _json_payload(
                    "detail",
                    slots={"car_ref": "这车"},
                    missing_slots=["current_car_id"],
                )
            ),
            current_slots={"current_car_id": "car_001"},
        )

        self.assertEqual(output.next_node, "detail")
        self.assertEqual(output.missing_slots, [])
        self.assertEqual(output.slots["current_car_id"], "car_001")
        self._assert_valid(output)

    def test_prompt_contains_dynamic_contract_and_context(self):
        # Prompt 必须包含动态规约、16 字段以及历史和当前槽位上下文。
        client = FakeClient(_json_payload("knowledge"))
        route_l2(
            "过户流程",
            llm_client=client,
            history=[{"role": "user", "content": "上一轮"}],
            current_slots={"brand": "本田"},
        )

        self.assertIn("intent_priority", client.last_prompt)
        self.assertIn("boundary_rules", client.last_prompt)
        self.assertIn("business_signals", client.last_prompt)
        self.assertIn("上一轮", client.last_prompt)
        self.assertIn("本田", client.last_prompt)
        for field_name in RouterOutput.__dataclass_fields__:
            self.assertIn(field_name, client.last_prompt)

    def test_missing_default_llm_configuration_falls_back_safely(self):
        # 未注入客户端且无 API key 时不能发起真实调用,应安全澄清。
        with patch.dict(os.environ, {}, clear=True):
            output = route_l2("过户流程")

        self.assertEqual(output.intent, "unknown")
        self.assertEqual(output.next_node, "clarify")
        self.assertIn("LLM_FAILURE", output.failure_reason)
        self._assert_valid(output)

    def test_falsey_injected_client_is_not_replaced(self):
        # 显式注入但 bool=False 的客户端仍必须被调用,不能触发默认网络客户端。
        client = FalseyFakeClient(_json_payload("knowledge"))
        with patch.dict(os.environ, {}, clear=True):
            output = route_l2("政策信息", llm_client=client)

        self.assertEqual(client.last_prompt != "", True)
        self.assertEqual(output.intent, "knowledge")
        self.assertEqual(output.next_node, "rag")
        self._assert_valid(output)

    def test_l2_failure_keeps_recommend_continuation_budget(self):
        # 回归: L2 网络失败时,若上一轮是 recommend 续接,必须离线保留已收 budget_max,
        # 继续追问缺的 usage/car_type,不能降级成 unknown 把预算清零。
        current_slots = {
            "budget_max": 160000,
            "last_intent": "recommend",
            "missing_slots": ["usage", "car_type"],
        }
        output = route_l2(
            "家用吧",
            llm_client=FakeClient(RuntimeError("connection error")),
            current_slots=current_slots,
        )

        self.assertEqual(output.intent, "recommend")
        self.assertEqual(output.slots.get("budget_max"), 160000)
        self.assertEqual(output.slots.get("usage"), "家用")
        self.assertEqual(output.next_node, "clarify")
        self.assertEqual(output.missing_slots, ["car_type"])
        self.assertNotEqual(output.intent, "unknown")

    def test_l2_failure_without_continuation_falls_back_unknown(self):
        # 非 recommend 续接上下文(上一轮不是 recommend)时,L2 失败仍走 unknown,
        # 旧行为保持不变。
        output = route_l2(
            "我想进一步了解一下",
            llm_client=FakeClient(RuntimeError("boom")),
            current_slots={"last_intent": "detail"},
        )

        self.assertEqual(output.intent, "unknown")
        self.assertEqual(output.next_node, "clarify")


if __name__ == "__main__":
    unittest.main()
