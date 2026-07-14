import logging
import os

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_deepseek import ChatDeepSeek

from services.file_history_store import FileChatMessageHistory
from services.vector_stores import VectorStoreService
from services.query_rewriter import QueryRewriter
import config.rag_conf as config
from services.rerank import rerank_step
from prompts.rag import build_rag_chat_prompt, format_documents_as_context

logger = logging.getLogger(__name__)


def get_history(session_id):
    return FileChatMessageHistory(session_id, "./chat_history")


class RagService(object):
    def __init__(self):
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )
        self.prompt_template = build_rag_chat_prompt()
        self.chat_model = ChatDeepSeek(
            model=config.chat_model_name,
            api_key=os.getenv("DEEPSEEK_API_KEY"),
        )
        self.query_rewriter = QueryRewriter()
        self.chain = self.__get_chain()

    def __get_chain(self):
        retriever = self.vector_service.get_retriever()

        def retrieve_and_wrap(value: dict) -> dict:
            query = value["input"]
            history = value.get("history", [])
            rewrite_result = self.query_rewriter.rewrite(query, history)
            if rewrite_result["contextual_changed"]:
                logger.info("[上下文改写] %r -> %r", query, rewrite_result["contextual_query"])
            if rewrite_result["hyde_applied"]:
                logger.info("[HyDE] %r -> %s...", rewrite_result["contextual_query"], rewrite_result["hyde_query"][:60])

            docs = retriever(
                rewrite_result["keyword_query"],
                vector_query=rewrite_result["search_query"],
            )
            logger.info("[wrap_for_rerank] query=%r, docs=%d", query, len(docs))
            for i, d in enumerate(docs[:5]):
                logger.info("  doc[%d]: %s...", i, d.page_content[:30])
            return {"query": query, "docs": docs, "rewrite": rewrite_result}

        def format_document(docs: list[Document]):
            return format_documents_as_context(docs)

        def format_for_prompt_template(value):
            new_value = {}
            new_value["input"] = value["input"]["input"]
            new_value["context"] = value["context"]
            new_value["history"] = value["input"]["history"]
            return new_value

        chain = (
                {
                    "input": RunnablePassthrough(),
                    "context": RunnableLambda(retrieve_and_wrap)
                               | RunnableLambda(rerank_step)
                               | format_document
                }
                | RunnableLambda(format_for_prompt_template)
                | self.prompt_template
                | self.chat_model
                | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history"
        )

        return conversation_chain
