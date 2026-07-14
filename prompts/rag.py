"""
RAG 服务相关的提示词与文案。

涉及的源码：
- services/rag_service.py
- engine/rag_engine.py
- graph/nodes.py（rag_node 输出格式）
"""

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


# ============ LLM Prompt（送入 ChatDeepSeek 的内容） ============

#: RAG 主系统提示词，定义助手人设与回答约束
RAG_SYSTEM_PROMPT = (
    "你是一个专业的二手车知识库问答助手。"
    "请严格以【参考资料】为主要依据回答用户问题，不要编造参考资料中没有的信息。"
    "如果参考资料不足以回答，请明确说明“当前知识库中没有找到足够信息”。"
    "回答要简洁、专业、准确。"
    "\n\n【参考资料】\n{context}"
)

#: 历史记录免责声明系统提示词
RAG_HISTORY_NOTICE_PROMPT = (
    "以下是用户的历史对话，仅用于理解上下文，不得替代参考资料作为事实依据："
)

#: 用户提问模板
RAG_USER_PROMPT_TEMPLATE = "请回答用户提问：{input}"


def build_rag_chat_prompt() -> ChatPromptTemplate:
    """构造 RAG 问答的完整 ChatPromptTemplate"""
    return ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("system", RAG_HISTORY_NOTICE_PROMPT),
            MessagesPlaceholder("history"),
            ("user", RAG_USER_PROMPT_TEMPLATE),
        ]
    )


# ============ 参考资料拼接 ============

#: 没有命中任何文档时塞入 {context} 的占位文本
RAG_EMPTY_CONTEXT_TEXT = "无相关资料"

#: 单条文档拼接模板（{content} = page_content，{metadata} = metadata 字典）
RAG_DOCUMENT_BLOCK_TEMPLATE = "文档内容：{content}\n文档元数据：{metadata}\n\n"


def format_documents_as_context(docs) -> str:
    """把检索到的文档列表拼接为送入 {context} 占位符的字符串"""
    if not docs:
        return RAG_EMPTY_CONTEXT_TEXT
    formatted = ""
    for doc in docs:
        content = doc.page_content if isinstance(doc, Document) else getattr(doc, "page_content", str(doc))
        metadata = doc.metadata if isinstance(doc, Document) else getattr(doc, "metadata", {})
        formatted += RAG_DOCUMENT_BLOCK_TEMPLATE.format(content=content, metadata=metadata)
    return formatted


# ============ 节点 / 引擎层的 RAG 文案 ============

#: graph.nodes.rag_node 在 rag_engine 不可用时返回的兜底答案
RAG_UNAVAILABLE_REPLY = "知识库暂时不可用。"

#: RAGEngine.query 出现异常时返回的答案模板（{error} = 异常字符串）
RAG_QUERY_ERROR_TEMPLATE = "知识库查询失败：{error}"

#: RAGEngine.query 默认来源标题（当 RAG 服务未返回真实来源时使用）
RAG_FALLBACK_SOURCE_TITLE = "本地知识库"

#: 单条来源缺失标题时的占位
RAG_SOURCE_UNKNOWN_TITLE = "未知来源"

#: 来源列表的拼接分隔符
RAG_SOURCE_SEPARATOR = " | "

#: 在答案末尾追加来源时使用的模板（{answer}=答案，{sources}=来源拼接结果）
RAG_ANSWER_WITH_SOURCES_TEMPLATE = "{answer}\n\n📚 来源：{sources}"
