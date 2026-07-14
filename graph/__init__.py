import logging

from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver
from graph.state import AgentState
from graph.nodes import create_nodes
from engine.chat_engine import ChatEngine
from engine.recommend_engine import RecommendEngine
from engine.rag_engine import RAGEngine
from services.react_engine import ReActEngine
from services.router_l1 import RouterL1Service
from services.tools import TOOL_SPECS


logger = logging.getLogger(__name__)


def create_agent(api_key: str, base_url: str = "https://api.openai.com/v1"):
    """创建完整的 LangGraph Agent"""

    # 初始化引擎
    chat_engine = ChatEngine(api_key=api_key, base_url=base_url)
    recommend_engine = RecommendEngine()
    rag_engine = RAGEngine()

    l1_service = None
    try:
        vector_service = rag_engine.rag_service.vector_service
        l1_service = RouterL1Service(
            embedding_model=vector_service.embedding,
            index_collection="intent_router_l1",
            chroma_store=vector_service.chroma,
        )
    except Exception as exc:
        logger.warning("L1 initialization failed; L2 fallback remains available: %s", exc)

    react_engine = ReActEngine(chat_engine, TOOL_SPECS)

    # 创建节点
    nodes = create_nodes(
        chat_engine,
        recommend_engine,
        rag_engine,
        l1_service=l1_service,
        react_engine=react_engine,
    )

    # 构建图
    workflow = StateGraph(AgentState)

    # 注册节点
    for name, func in nodes.items():
        workflow.add_node(name, func)

    # 入口固定为 extract（首轮问候由 router 层处理）
    workflow.add_edge(START, "extract")

    # extract 节点后的条件路由（根据意图路由到对应节点）
    workflow.add_conditional_edges(
        "extract",
        lambda state: state.get("stage", "recommend"),
        path_map={
            "recommend": "recommend",
            "detail": "detail",
            "compare": "compare",
            "rag": "rag",
            "chitchat": "chitchat",
            "clarify": "clarify",
            "out_of_scope": "out_of_scope",
            "tool": "react",
            "react": "react",
        }
    )

    # 所有节点都直接结束，没有循环边
    workflow.add_edge("recommend", END)
    workflow.add_edge("detail", END)
    workflow.add_edge("compare", END)
    workflow.add_edge("rag", END)
    workflow.add_edge("chitchat", END)
    workflow.add_edge("clarify", END)
    workflow.add_edge("out_of_scope", END)
    workflow.add_edge("react", END)

    # 短期记忆（内存 checkpoint，支持续聊状态恢复）
    memory = MemorySaver()

    return workflow.compile(checkpointer=memory)


# 导出（运行时初始化）
agent = None  # 由 main.py 初始化
