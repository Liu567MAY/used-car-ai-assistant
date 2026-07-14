import os
import logging
from typing import List

import dashscope
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


"""
  API 超时、网络错误、鉴权失败等任何异常，都降级返回原始顺序的前 top_n 个。

  整体流程

  输入: query + RRF 融合后的文档列表
            ↓
      调用 DashScope gte-rerank-v2
            ↓
      ┌──── 成功 ────┐──── 失败/超时 ────┐
      ↓                              ↓
  按 Re-rank 分数重排序        降级：原样返回前 top_n
      ↓
  写入 rerank_score 到 metadata
      ↓
  返回前 top_n 个文档

  一个设计亮点

  两层降级保护：
  1. API 返回空 → 降级
  2. API 抛异常 → 降级
  
  """

class Reranker:
    def __init__(self, top_n: int = None):
        self.top_n = top_n or int(os.getenv("RERANK_TOP_N", "3"))
        self.api_key = os.getenv("DASHSCOPE_API_KEY")
        logger.info(f"[Reranker] init: api_key={'set' if self.api_key else 'NOT SET'}, top_n={self.top_n}")

    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        if not documents:
            return []

        logger.info(f"[Reranker] rerank: query='{query}', docs={len(documents)}")

        try:
            dashscope.api_key = self.api_key
            
            response = dashscope.TextReRank.call(
                model='gte-rerank-v2',
                query=query,
                documents=[d.page_content for d in documents],
                top_n=self.top_n,
                api_key=self.api_key,
                timeout=10,
            )

            if response is None or response.output is None:
                logger.warning("[Rerank] API returned empty response, fallback")
                return documents[:self.top_n]

            ranked = []
            for item in response.output.results:
                idx = item.index
                if idx < 0 or idx >= len(documents):
                    continue
                doc = documents[idx]
                doc.metadata["rerank_score"] = float(item.relevance_score)
                ranked.append(doc)

            logger.info(f"[Rerank] success: {len(ranked)} docs ranked")
            return ranked[:self.top_n]

        except Exception as e:
            logger.exception(f"[Rerank] failed: {e}, fallback")
            return documents[:self.top_n]


_reranker = Reranker()

def rerank_step(inputs: dict) -> List[Document]:
    logger.info(f"[rerank_step] input keys: {inputs.keys() if isinstance(inputs, dict) else type(inputs)}")
    query = inputs.get("query") or inputs.get("input", "")
    docs = inputs.get("docs", [])
    return _reranker.rerank(query, docs)