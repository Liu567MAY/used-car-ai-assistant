"""
LangGraph 节点编排层
职责：定义状态流转节点，调用 engine 完成具体逻辑
"""

from dataclasses import asdict
from langchain_core.messages import AIMessage
from langchain_core.messages import HumanMessage
from graph.state import AgentState, CarPreference
from engine.chat_engine import ChatEngine
from engine.recommend_engine import RecommendEngine
from services.multi_intent_planner import execute_plan, plan_sub_intents
from services.router_pipeline import route_intent
from prompts.graph_nodes import OUT_OF_SCOPE_REPLY
from prompts.rag import (
    RAG_UNAVAILABLE_REPLY,
    RAG_SOURCE_UNKNOWN_TITLE,
    RAG_SOURCE_SEPARATOR,
    RAG_ANSWER_WITH_SOURCES_TEMPLATE,
)


_PREFERENCE_FIELDS = frozenset(CarPreference.__annotations__)


def _recommendation_ids(results: list[dict]) -> list[str]:
    ids: list[str] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        car = result.get("car")
        candidate = car.get("id") if isinstance(car, dict) else getattr(car, "id", "")
        if isinstance(candidate, str) and candidate.strip():
            ids.append(candidate.strip())
    return ids


def create_nodes(
    chat_engine: ChatEngine,
    recommend_engine: RecommendEngine,
    rag_engine=None,
    l1_service=None,
    react_engine=None,
):
    """工厂函数：创建节点闭包（注入引擎实例）"""

    def extract_node(state: AgentState) -> AgentState:
        """v1.2 分层路由：L0 -> L2 -> L3 -> validate。"""
        # 获取最后一条用户消息
        user_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        if not user_msgs:
            return state

        last_user_msg = user_msgs[-1].content

        recommendations = state.get("recommendations") or state.get("recommendation_ids", [])
        current_slots = {
            **state.get("slot_memory", {}),
            **state.get("preference", {}),
            "recommendations": recommendations,
            "current_car_id": state.get("current_car_id"),
            "last_intent": state.get("last_intent"),
            "last_compare_ids": state.get("last_compare_ids"),
            "missing_slots": list(state.get("missing_slots") or []),
        }
        router_output = route_intent(
            query=last_user_msg,
            llm_client=chat_engine,
            history=state.get("messages", [])[-6:],
            current_slots=current_slots,
            l1_service=l1_service,
        )

        preference_updates = {
            key: value
            for key, value in router_output.slots.items()
            if key in _PREFERENCE_FIELDS and value not in (None, "")
        }
        preference = {
            **state.get("preference", {}),
            **preference_updates,
        }
        slot_memory = {
            **state.get("slot_memory", {}),
            **router_output.slots,
        }
        missing_slots = list(router_output.missing_slots or [])
        next_node = router_output.next_node or router_output.intent or "needs"

        if next_node == "tool":
            next_node = "react"

        original_query = router_output.original_query or last_user_msg
        resolved_query = router_output.resolved_query or original_query
        current_car_id = (
            router_output.slots.get("current_car_id")
            or router_output.slots.get("car_id")
            or state.get("current_car_id")
        )

        return {
            **state,
            "original_query": original_query,
            "resolved_query": resolved_query,
            "intent": router_output.intent,
            "confidence": router_output.confidence,
            "slots": dict(router_output.slots),
            "is_complex": router_output.is_complex,
            "preference": preference,
            "slot_memory": slot_memory,
            "last_intent": router_output.intent,
            "missing_slots": missing_slots,
            "stage": next_node,
            "router_output": asdict(router_output),
            "current_car_id": current_car_id,
            "clarify_question": router_output.clarify_question,
            "clarify_options": list(router_output.clarify_options or []),
            "turn_count": state.get("turn_count", 0) + 1,
        }

    def clarify_node(state: AgentState) -> AgentState:
        """处理 v1.2 路由澄清输出。"""
        reply = state.get("clarify_question") or "我还需要补充一点信息,才能继续帮您处理。"
        options = state.get("clarify_options") or []
        if options:
            reply = f"{reply}\n" + "\n".join(f"- {option}" for option in options)

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=reply)],
            "stage": "needs"
        }

    def recommend_node(state: AgentState) -> AgentState:
        """生成推荐"""
        # 关键槽位（必须收集才能推荐）
        critical_slots = {"budget_max", "usage", "car_type"}
        missing_slots = state.get("missing_slots", [])
        missing_critical = critical_slots & set(missing_slots)

        # 关键信息不完整：追问而非推荐
        if missing_critical:
            reply = chat_engine.generate_clarify_question(
                list(missing_critical),
                state.get("turn_count", 0)
            )
            return {
                **state,
                "messages": state["messages"] + [AIMessage(content=reply)],
                "stage": "needs"
            }

        # 调用推荐引擎
        results = recommend_engine.recommend(state["preference"])

        # 格式化回复
        reply = chat_engine.format_recommendation_reply(
            [{"brand": r["car"].brand, "model": r["car"].model,
              "price": r["car"].price, "year": r["car"].year,
              "color": r["car"].color, "match_reason": r["match_reason"]}
             for r in results],
            state
        )

        # 更新当前推荐列表到状态
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=reply)],
            "recommendations": results,
            "recommendation_ids": _recommendation_ids(results),
            "stage": "confirm"
        }

    def detail_node(state: AgentState) -> AgentState:
        """处理车辆详情查询"""
        user_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        if not user_msgs:
            return state

        last_user_msg = user_msgs[-1].content

        # 确定当前讨论的车辆ID
        current_car_id = state.get("current_car_id")
        if not current_car_id and state.get("recommendations"):
            # 默认第一款
            current_car_id = state["recommendations"][0]["car"].id

        reply = chat_engine.generate_detail_reply(last_user_msg, current_car_id)

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=reply)],
            "current_car_id": current_car_id,
            "stage": "confirm"
        }

    def compare_node(state: AgentState) -> AgentState:
        """处理车辆对比"""
        user_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        if not user_msgs:
            return state

        last_user_msg = user_msgs[-1].content
        reply = chat_engine.generate_compare_reply(last_user_msg, state.get("recommendations", []))

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=reply)],
            "stage": "confirm"
        }

    def chitchat_node(state: AgentState) -> AgentState:
        """处理闲聊/寒暄"""
        user_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        if not user_msgs:
            return state

        last_user_msg = user_msgs[-1].content
        reply = chat_engine.generate_chitchat_reply(last_user_msg)

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=reply)],
            "stage": state.get("stage", "needs")  # 保持当前阶段
        }

    def out_of_scope_node(state: AgentState) -> AgentState:
        """处理超出范围的话题"""
        reply = OUT_OF_SCOPE_REPLY
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=reply)],
            "stage": "needs"  # 引导回需求收集
        }

    def rag_node(state: AgentState) -> AgentState:
        """RAG 知识问答节点"""
        # 获取用户问题
        user_msgs = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        query = user_msgs[-1].content

        # 调用本地 RAG
        if rag_engine:
            rag_result = rag_engine.query(
                query=query,
                session_id=state.get("session_id", "default"),
                car_id=state.get("current_car_id"),
                brand=state["preference"].get("brand")
            )
        else:
            rag_result = {"answer": RAG_UNAVAILABLE_REPLY, "sources": []}

        # 组装回复
        answer = rag_result.get("answer", "")
        sources = rag_result.get("sources", [])

        if sources:
            source_text = RAG_SOURCE_SEPARATOR.join(
                [s.get("title", RAG_SOURCE_UNKNOWN_TITLE) for s in sources]
            )
            reply = RAG_ANSWER_WITH_SOURCES_TEMPLATE.format(answer=answer, sources=source_text)
        else:
            reply = answer

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=reply)],
            "last_rag_answer": answer,
            "stage": "confirm"  # RAG后进入确认阶段，用户可以继续追问
        }

    def _planner_executor(node):
        def execute(slots: dict, planner_state: dict) -> dict:
            preference = {
                **planner_state.get("preference", {}),
                **{
                    key: value
                    for key, value in slots.items()
                    if key in _PREFERENCE_FIELDS and value not in (None, "")
                },
            }
            sub_state = {
                **planner_state,
                "slots": dict(slots),
                "preference": preference,
            }
            before_count = len(sub_state.get("messages", []))
            result = node(sub_state)
            new_messages = result.get("messages", [])[before_count:]
            answer = new_messages[-1].content if new_messages else ""
            if not answer:
                return {"success": False, "error": "子意图未生成答复"}
            updates = {
                key: value
                for key, value in result.items()
                if key not in {"messages", "stage", "router_output", "intent", "slots"}
                and planner_state.get(key) != value
            }
            return {"success": True, "answer": answer, "state_updates": updates}

        return execute

    sub_intent_executors = {
        "recommend": _planner_executor(recommend_node),
        "detail": _planner_executor(detail_node),
        "knowledge": _planner_executor(rag_node),
        "compare": _planner_executor(compare_node),
        "chitchat": _planner_executor(chitchat_node),
        "out_of_scope": _planner_executor(out_of_scope_node),
    }

    def _react_failure(
        state: AgentState,
        reason: str,
        partial_answer: str = "",
        missing_slots: list[str] | None = None,
    ) -> AgentState:
        question = f"复杂请求处理未完成({reason}),请补充信息或拆分需求后重试。"
        reply = f"{partial_answer}\n{question}" if partial_answer else question
        result = {
            **state,
            "messages": state["messages"] + [AIMessage(content=reply)],
            "clarify_question": question,
            "clarify_options": ["补充信息后重试", "拆分为单个需求", "取消操作"],
            "stage": "clarify",
        }
        if missing_slots:
            result["missing_slots"] = list(missing_slots)
        return result

    def _prepare_tool_call(state: AgentState) -> tuple[AgentState, list[str]]:
        router_output = state.get("router_output") or {}
        router_slots = router_output.get("slots") or state.get("slots") or {}
        if not isinstance(router_slots, dict):
            return state, []

        params = {}
        for source in (
            state.get("slot_memory"),
            state.get("slots"),
            router_slots.get("tool_params"),
            router_slots,
        ):
            if isinstance(source, dict):
                params.update(source)
        car_refs = params.get("car_refs")
        if isinstance(car_refs, list):
            if car_refs:
                params.setdefault("car_ref_1", car_refs[0])
            if len(car_refs) > 1:
                params.setdefault("car_ref_2", car_refs[1])
        inventory_filter = params.get("inventory_filter")
        if isinstance(inventory_filter, dict):
            for name, value in inventory_filter.items():
                params.setdefault(name, value)

        tool_name = params.get("tool_name")
        tools = getattr(react_engine, "tools", {}) if react_engine is not None else {}
        tool = tools.get(tool_name) if isinstance(tools, dict) else None
        if tool is None:
            return state, []
        missing = [
            name
            for name in tool.required_params
            if params.get(name) is None
            or (isinstance(params.get(name), str) and not params[name].strip())
        ]
        if missing:
            return state, missing

        enriched_slots = {**router_slots, **params}
        enriched_router_output = {**router_output, "slots": enriched_slots}
        return {
            **state,
            "slots": enriched_slots,
            "router_output": enriched_router_output,
        }, []

    def _run_agent_react(state: AgentState, query: str) -> AgentState:
        if react_engine is None:
            return _react_failure(state, "REACT_ENGINE_UNAVAILABLE")
        router_output = state.get("router_output") or {}
        router_slots = router_output.get("slots") or state.get("slots") or {}
        history = list(state.get("messages", [])[-6:])
        if router_slots:
            history.append({"role": "system", "content": f"已解析槽位:{router_slots}"})
        try:
            result = react_engine.run(query, history=history)
        except Exception as exc:
            return _react_failure(state, f"REACT_NODE_ERROR:{type(exc).__name__}:{exc}")
        if not result.success:
            return _react_failure(state, result.aborted_reason or "REACT_FAILED")
        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=result.answer)],
            "stage": "confirm",
        }

    def react_node(state: AgentState) -> AgentState:
        """Split agent ReAct tool calls from serial multi-intent execution."""
        router_output = state.get("router_output") or {}
        intent = state.get("intent") or router_output.get("intent", "")
        user_msgs = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
        query = state.get("resolved_query") or (user_msgs[-1].content if user_msgs else "")

        if intent == "tool_call":
            prepared_state, missing = _prepare_tool_call(state)
            if missing:
                return _react_failure(
                    state,
                    f"TOOL_PARAMS_MISSING:{','.join(missing)}",
                    missing_slots=missing,
                )
            return _run_agent_react(prepared_state, query)
        if intent == "multi_intent":
            plan = plan_sub_intents(router_output, executors=sub_intent_executors)
            result = execute_plan(plan, state)
            if not result["success"]:
                return _react_failure(
                    state,
                    result["failure_reason"] or "MULTI_INTENT_FAILED",
                    result["answer"],
                )
            return {
                **state,
                **result["state_updates"],
                "messages": state["messages"] + [AIMessage(content=result["answer"])],
                "stage": "confirm",
            }
        if state.get("is_complex"):
            return _run_agent_react(state, query)
        return _react_failure(state, f"UNSUPPORTED_REACT_INTENT:{intent or 'unknown'}")

    # 返回所有节点函数
    return {
        "extract": extract_node,
        "clarify": clarify_node,
        "recommend": recommend_node,
        "detail": detail_node,
        "compare": compare_node,
        "chitchat": chitchat_node,
        "out_of_scope": out_of_scope_node,
        "rag": rag_node,
        "react": react_node,
    }
