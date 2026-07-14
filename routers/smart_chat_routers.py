import logging
import os

from fastapi import APIRouter
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel

# 导入你的 LangGraph agent
from graph import create_agent
from graph.state import AgentState
from schemas.chat_model import ChatRequest, ChatResponse
from prompts.chat import ROUTER_NO_AI_REPLY

router = APIRouter(prefix="/api/smartchat", tags={"smartchat"})
logger = logging.getLogger(__name__)

# 初始化 agent（全局单例）
agent = create_agent(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)


def _build_cars_data(recommendations: list) -> dict:
    """构建车辆推荐数据"""
    if not recommendations:
        return {}
    return {
        "cars": [
            {
                "id": r["car"].id,
                "brand": r["car"].brand,
                "model": r["car"].model,
                "price": r["car"].price,
                "year": r["car"].year,
                "match_score": r["score"]
            }
            for r in recommendations
        ]
    }


def _build_continuation_state(messages: list, session_id: str) -> AgentState:
    """构建常规续聊的输入状态。

    只携带本轮新消息,不重置 preference/slot_memory/missing_slots 等跨轮状态:
    LangGraph checkpoint 会按 thread_id 恢复上一轮已积累的状态,显式传空字典
    会覆盖它们并丢失多轮槽位续接。新会话需要初始化的字段应走新会话分支。
    """
    return AgentState(
        messages=messages,
        stage="needs",
        is_first_turn=False,
        session_id=session_id,
    )


def _invoke_agent(state: AgentState, config: dict) -> tuple:
    """调用 agent 并返回结果、AI回复、消息类型和车辆数据"""
    result = agent.invoke(state, config=config)
    
    # 提取最后一条 AI 回复
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    ai_reply = ai_messages[-1].content if ai_messages else ROUTER_NO_AI_REPLY
    
    # 判断类型
    msg_type = result.get("stage", "unknown")
    if result.get("recommendations"):
        msg_type = "recommendation"
    
    # 构建车辆数据
    data = _build_cars_data(result.get("recommendations"))
    
    return result, ai_reply, msg_type, data


@router.post("/ask")
async def ask_question(request: ChatRequest):
    try:
        # 生成或复用 session_id（测试阶段固定值，后续接入用户系统）
        session_id = request.session_id or "demo_001"

        # LangGraph checkpoint 配置（thread_id 用于区分会话）
        config = {"configurable": {"thread_id": session_id}}

        # 新对话且消息为空：只返回欢迎语，不执行完整图流程
        if request.is_new and not request.message.strip():
            from engine.chat_engine import ChatEngine

            chat_engine = ChatEngine(
                api_key=os.getenv("DEEPSEEK_API_KEY"),
                base_url="https://api.deepseek.com"
            )
            reply = chat_engine.first_greeting()
            return ChatResponse(
                success=True,
                session_id=session_id,
                answer=reply,
                type="greeting",
                data={}
            )

        # 构建当前轮次的输入
        messages = [HumanMessage(content=request.message)]

        # 新对话且消息不为空：先返回问候语，再处理用户消息
        if request.is_new and request.message.strip():
            from engine.chat_engine import ChatEngine

            chat_engine = ChatEngine(
                api_key=os.getenv("DEEPSEEK_API_KEY"),
                base_url="https://api.deepseek.com"
            )
            greeting_reply = chat_engine.first_greeting()

            # 构建 State
            state = AgentState(
                messages=messages,
                preference={},
                missing_slots=["budget_max", "usage", "car_type"],
                recommendations=[],
                stage="needs",
                is_first_turn=False,  # 已经问候过了
                session_id=session_id
            )

            # 调用 LangGraph
            _, ai_reply, msg_type, data = _invoke_agent(state, config)

            # 返回问候语和用户消息的处理结果
            return ChatResponse(
                success=True,
                session_id=session_id,
                answer=f"{greeting_reply}\n\n{ai_reply}",
                type="greeting_and_recommendation" if msg_type == "recommendation" else "greeting",
                data=data
            )

        # 常规对话处理:只携带本轮新消息,不重置 preference/slot_memory 等跨轮状态。
        # checkpoint 会按 thread_id 恢复上一轮已积累的 preference/slot_memory/missing_slots,
        # 显式传空字典会覆盖这些状态,导致多轮槽位续接丢失。
        state = _build_continuation_state(messages, session_id)

        # 调用 LangGraph
        _, answer, msg_type, data = _invoke_agent(state, config)

        return ChatResponse(
            success=True,
            session_id=session_id,
            answer=answer,
            type=msg_type,
            data=data
        )

    except Exception as e:
        logger.exception("smartchat ask failed session_id=%r message=%r", request.session_id, request.message)
        return ChatResponse(
            success=False,
            session_id=request.session_id,
            answer="抱歉，系统处理时遇到问题，请稍后再试。",
            type="error",
            error=str(e)
        )
