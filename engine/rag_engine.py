from typing import Dict, Optional
from services.rag_service import RagService  # 你的 RAG 路径
from prompts.rag import (
    RAG_FALLBACK_SOURCE_TITLE,
    RAG_QUERY_ERROR_TEMPLATE,
)


class RAGEngine:
    """RAG 引擎适配器：封装你的 RagService，适配 LangGraph 调用"""

    def __init__(self):
        self.rag_service = RagService()

    def query(self, query: str, session_id: str = "default",
              car_id: Optional[str] = None, brand: Optional[str] = None) -> Dict:
        """
        调用本地 RAG 服务
        返回: {"answer": str, "sources": List[dict]}
        """
        try:
            # 调用你的 RagService
            # 你的 chain 接收 {"input": str, "history": [...]} 格式
            result = self.rag_service.chain.invoke(
                {"input": query, "history": []},
                config={"configurable": {"session_id": session_id}}
            )

            # 你的 RAG 返回的是字符串（StrOutputParser），需要包装
            return {
                "answer": result,
                "sources": [{"title": RAG_FALLBACK_SOURCE_TITLE}]  # 你的 RAG 没返回来源，先兜底
            }

        except Exception as e:
            return {
                "answer": RAG_QUERY_ERROR_TEMPLATE.format(error=str(e)),
                "sources": []
            }
