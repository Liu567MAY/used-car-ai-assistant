from langchain_chroma import Chroma
from langchain_core.documents import Document
import config.rag_conf as config
import psycopg2
import jieba
import json
import logging
from typing import List, Dict
from dataclasses import dataclass

logger = logging.getLogger(__name__)


KEYWORD_STOP_WORDS = {
    "的", "了", "吗", "呢", "啊", "吧", "呀", "么",
    "有", "是", "在", "和", "与", "或", "及", "等",
    "什么", "哪些", "哪个", "哪种", "哪里", "为何", "为什么",
    "怎么", "怎样", "如何", "多少", "是否", "能否", "可以", "有没有",
    "一下", "一些", "有关", "关于", "需要", "进行",
}


@dataclass
class RetrieveResult:
    doc_id: str
    chunk_id: str
    content: str
    source: str
    vector_score: float = 0.0
    keyword_score: float = 0.0
    vector_rank: int = 999
    keyword_rank: int = 999
    rrf_score: float = 0.0
    chunk_type: str = ""
    parent_id: str = ""
    matched_chunk_id: str = ""
    matched_chunk_type: str = ""
    category: str = ""
    images: list = None
    heading_path: str = ""
    page: int = 0


class VectorStoreService(object):
    def __init__(self, embedding):
        self.embedding = embedding
        self.k = 60  # RRF 常数

        # Chroma
        self.chroma = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )

        # PG
        # PG 连接，显式设置 UTF-8 编码
        self.pg_conn = psycopg2.connect(
            host=config.pg_host,
            port=config.pg_port,
            dbname=config.pg_database,
            user=config.pg_user,
            password=config.pg_password,
        )
        self.pg_conn.set_client_encoding('UTF8')  # ← 新增

        # 验证连接
        with self.pg_conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            db = cur.fetchone()[0]
            logger.info("[PG] 连接的数据库: %s", db)

    def _ensure_plan02_columns(self):
        with self.pg_conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS doc_index (
                    chunk_id    TEXT PRIMARY KEY,
                    doc_id      TEXT NOT NULL,
                    content     TEXT NOT NULL,
                    content_tsv TSVECTOR,
                    source      TEXT,
                    chunk_type  TEXT,
                    parent_id   TEXT,
                    create_time TIMESTAMP,
                    operator    TEXT
                );
                ALTER TABLE doc_index ADD COLUMN IF NOT EXISTS category TEXT;
                ALTER TABLE doc_index ADD COLUMN IF NOT EXISTS images JSONB DEFAULT '[]'::jsonb;
                ALTER TABLE doc_index ADD COLUMN IF NOT EXISTS heading_path TEXT;
                ALTER TABLE doc_index ADD COLUMN IF NOT EXISTS page INTEGER DEFAULT 0;
            """)
            self.pg_conn.commit()

    def get_retriever(self):
        def retriever_fn(query: str, vector_query: str = None):
            return self.hybrid_retrieve(query, vector_query=vector_query)

        return retriever_fn

    def _get_chunks_by_ids(self, chunk_ids: List[str]) -> Dict[str, dict]:
        """根据 chunk_id 批量查询 PG 中的 chunk 元数据"""
        chunk_ids = [chunk_id for chunk_id in chunk_ids if chunk_id]
        if not chunk_ids:
            return {}
        self._ensure_plan02_columns()

        sql = """
            SELECT chunk_id, doc_id, content, source, chunk_type, parent_id,
                   COALESCE(category, '') AS category,
                   COALESCE(images, '[]'::jsonb)::text AS images,
                   COALESCE(heading_path, '') AS heading_path,
                   COALESCE(page, 0) AS page
            FROM public.doc_index
            WHERE chunk_id = ANY(%s)
        """

        with self.pg_conn.cursor() as cur:
            cur.execute(sql, (chunk_ids,))
            rows = cur.fetchall()

        return {
            row[0]: {
                "chunk_id": row[0],
                "doc_id": row[1],
                "content": row[2],
                "source": row[3],
                "chunk_type": row[4],
                "parent_id": row[5],
                "category": row[6],
                "images": _loads_json(row[7], []),
                "heading_path": row[8],
                "page": row[9],
            }
            for row in rows
        }

    def _vector_search(self, query: str, k: int = 5) -> List[Dict]:
        """Chroma 向量检索"""
        results = self.chroma.similarity_search_with_score(query, k=k)
        ranked = []
        for rank, (doc, score) in enumerate(results, start=1):
            raw_chunk_id = doc.metadata.get("chunk_id", "")
            if not raw_chunk_id and hasattr(doc, 'id') and doc.id:
                raw_chunk_id = doc.id

            chunk_id = raw_chunk_id
            if raw_chunk_id and "_small_" not in raw_chunk_id and "_big_" not in raw_chunk_id and "_" in raw_chunk_id:
                raw_doc_id, idx = raw_chunk_id.rsplit("_", 1)
                if idx.isdigit():
                    chunk_id = f"{raw_doc_id}_small_{idx}"

            if "_small_" in chunk_id:
                doc_id = chunk_id.split("_small_", 1)[0]
            elif "_big_" in chunk_id:
                doc_id = chunk_id.split("_big_", 1)[0]
            else:
                doc_id = chunk_id.rsplit("_", 1)[0] if "_" in chunk_id else chunk_id

            ranked.append({
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "content": doc.page_content,
                "source": doc.metadata.get("source", ""),
                "score": score,
                "rank": rank,
            })

        chunk_map = self._get_chunks_by_ids([r["chunk_id"] for r in ranked])
        for r in ranked:
            pg_chunk = chunk_map.get(r["chunk_id"])
            if pg_chunk:
                r["doc_id"] = pg_chunk["doc_id"]
                r["source"] = pg_chunk["source"]
                r["chunk_type"] = pg_chunk["chunk_type"]
                r["parent_id"] = pg_chunk["parent_id"]
                r["category"] = pg_chunk.get("category", "")
                r["images"] = pg_chunk.get("images", [])
                r["heading_path"] = pg_chunk.get("heading_path", "")
                r["page"] = pg_chunk.get("page", 0)
            else:
                r["chunk_type"] = "small" if "_small_" in r["chunk_id"] else ""
                r["parent_id"] = ""
                r["category"] = doc.metadata.get("category", "")
                r["images"] = doc.metadata.get("images", [])
                r["heading_path"] = doc.metadata.get("heading_path", "")
                r["page"] = doc.metadata.get("page", 0)
        return ranked
    def _tokenize_keyword_query(self, query: str) -> List[str]:
        """对用户问题分词并过滤疑问词、虚词，避免全文检索条件过严"""
        tokens = []
        for token in jieba.cut(query):
            token = token.strip()
            if not token:
                continue
            if token in KEYWORD_STOP_WORDS:
                continue
            if len(token) == 1 and not token.isalnum():
                continue
            tokens.append(token)
        return tokens

    def _keyword_search(self, query: str, k: int = 5) -> List[Dict]:
        """PG 关键词检索，优先使用 PostgreSQL 全文检索"""
        tokens = self._tokenize_keyword_query(query)
        tokenized_query = " ".join(tokens)

        if not tokenized_query:
            return []

        if tokenized_query != query:
            logger.info("[关键词检索] 全文检索查询词清洗: %r -> %r", query, tokenized_query)

        sql = """
            SELECT
                chunk_id,
                doc_id,
                content,
                source,
                chunk_type,
                parent_id,
                ts_rank(content_tsv, plainto_tsquery('simple', %s)) AS score
            FROM public.doc_index
            WHERE content_tsv @@ plainto_tsquery('simple', %s)
            ORDER BY score DESC
            LIMIT %s
        """

        with self.pg_conn.cursor() as cur:
            cur.execute(sql, (tokenized_query, tokenized_query, k))
            rows = cur.fetchall()

        if not rows and getattr(config, "keyword_fallback_enabled", True):
            logger.warning("[关键词检索] 全文检索无结果，降级为 POSITION 子串匹配，query=%r", query)
            rows = self._keyword_search_fallback(query, k)

        ranked = []
        for rank, row in enumerate(rows, start=1):
            ranked.append({
                "doc_id": row[1],
                "chunk_id": row[0],
                "content": row[2],
                "source": row[3],
                "score": row[6],
                "rank": rank,
                "chunk_type": row[4],
                "parent_id": row[5],
            })
        return ranked

    def _keyword_search_fallback(self, query: str, k: int = 5) -> List[tuple]:
        """全文检索无结果时，降级为 POSITION 子串匹配"""
        tokens = [t for t in self._tokenize_keyword_query(query) if len(t.strip()) > 1]

        if not tokens:
            return []

        compact_content_sql = "regexp_replace(content, '\\s+', '', 'g')"
        match_expr = f"(POSITION(%s IN content) > 0 OR POSITION(%s IN {compact_content_sql}) > 0)"
        conditions = " OR ".join([match_expr for _ in tokens])
        score_expr = " + ".join([
            f"CASE WHEN {match_expr} THEN 1 ELSE 0 END"
            for _ in tokens
        ])
        score_params = [token for token in tokens for _ in range(2)]
        where_params = [token for token in tokens for _ in range(2)]
        params = score_params + where_params + [k]

        sql = f"""
            SELECT
                chunk_id,
                doc_id,
                content,
                source,
                chunk_type,
                parent_id,
                ({score_expr})::float AS score
            FROM public.doc_index
            WHERE {conditions}
            ORDER BY score DESC
            LIMIT %s
        """

        with self.pg_conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()

    def _rrf_fusion(self, vector_results: List[Dict], keyword_results: List[Dict], top_n: int = 5) -> List[
        RetrieveResult]:
        """RRF 融合"""
        all_docs: Dict[str, RetrieveResult] = {}

        for r in vector_results:
            did = r["doc_id"]
            cid = r["chunk_id"]
            key = f"{did}_{cid}"
            if key not in all_docs:
                all_docs[key] = RetrieveResult(
                    doc_id=did,
                    chunk_id=cid,
                    content=r["content"],
                    source=r["source"],
                    chunk_type=r.get("chunk_type", ""),
                    parent_id=r.get("parent_id") or "",
                    matched_chunk_id=cid,
                    matched_chunk_type=r.get("chunk_type", ""),
                    category=r.get("category", ""),
                    images=r.get("images", []),
                    heading_path=r.get("heading_path", ""),
                    page=r.get("page", 0),
                )
            all_docs[key].vector_score = r["score"]
            all_docs[key].vector_rank = r["rank"]
            all_docs[key].rrf_score += 1.0 / (self.k + r["rank"])
            if not all_docs[key].chunk_type and r.get("chunk_type"):
                all_docs[key].chunk_type = r["chunk_type"]
            if not all_docs[key].parent_id and r.get("parent_id"):
                all_docs[key].parent_id = r["parent_id"]
            if not all_docs[key].matched_chunk_id:
                all_docs[key].matched_chunk_id = cid
            if not all_docs[key].matched_chunk_type and r.get("chunk_type"):
                all_docs[key].matched_chunk_type = r["chunk_type"]

        for r in keyword_results:
            did = r["doc_id"]
            cid = r["chunk_id"]
            key = f"{did}_{cid}"
            if key not in all_docs:
                all_docs[key] = RetrieveResult(
                    doc_id=did,
                    chunk_id=cid,
                    content=r["content"],
                    source=r["source"],
                    chunk_type=r.get("chunk_type", ""),
                    parent_id=r.get("parent_id") or "",
                    matched_chunk_id=cid,
                    matched_chunk_type=r.get("chunk_type", ""),
                    category=r.get("category", ""),
                    images=r.get("images", []),
                    heading_path=r.get("heading_path", ""),
                    page=r.get("page", 0),
                )
            all_docs[key].keyword_score = r["score"]
            all_docs[key].keyword_rank = r["rank"]
            all_docs[key].rrf_score += 1.0 / (self.k + r["rank"])
            if not all_docs[key].chunk_type and r.get("chunk_type"):
                all_docs[key].chunk_type = r["chunk_type"]
            if not all_docs[key].parent_id and r.get("parent_id"):
                all_docs[key].parent_id = r["parent_id"]
            if not all_docs[key].matched_chunk_id:
                all_docs[key].matched_chunk_id = cid
            if not all_docs[key].matched_chunk_type and r.get("chunk_type"):
                all_docs[key].matched_chunk_type = r["chunk_type"]

        sorted_results = sorted(all_docs.values(), key=lambda x: x.rrf_score, reverse=True)
        return sorted_results[:top_n]

    def _expand_to_parent_chunks(self, results: List[RetrieveResult]) -> List[RetrieveResult]:
        """小块命中后回溯到父级大块，保留原命中小块信息"""
        if not getattr(config, "parent_context_enabled", True):
            return results

        parent_ids = []
        for r in results:
            if r.chunk_type == "small" and r.parent_id:
                parent_ids.append(r.parent_id)
            elif r.chunk_type == "big":
                parent_ids.append(r.chunk_id)

        parent_map = self._get_chunks_by_ids(parent_ids)
        expanded: Dict[str, RetrieveResult] = {}
        fallback_results: List[RetrieveResult] = []

        for r in results:
            target_chunk_id = r.parent_id if r.chunk_type == "small" and r.parent_id else r.chunk_id
            parent = parent_map.get(target_chunk_id)

            if not parent:
                fallback_results.append(r)
                continue

            if target_chunk_id in expanded:
                continue

            expanded[target_chunk_id] = RetrieveResult(
                doc_id=parent["doc_id"],
                chunk_id=parent["chunk_id"],
                content=parent["content"],
                source=parent["source"],
                vector_score=r.vector_score,
                keyword_score=r.keyword_score,
                vector_rank=r.vector_rank,
                keyword_rank=r.keyword_rank,
                rrf_score=r.rrf_score,
                chunk_type=parent["chunk_type"] or "big",
                parent_id=parent["chunk_id"],
                matched_chunk_id=r.matched_chunk_id or r.chunk_id,
                matched_chunk_type=r.matched_chunk_type or r.chunk_type,
                category=parent.get("category", ""),
                images=parent.get("images", []),
                heading_path=parent.get("heading_path", ""),
                page=parent.get("page", 0),
            )

        expanded_results = list(expanded.values()) + fallback_results
        return sorted(expanded_results, key=lambda x: x.rrf_score, reverse=True)


    def hybrid_retrieve(self, query: str, vector_query: str = None) -> List[Document]:
        """混合检索入口"""
        vector_query = vector_query or query
        try:
            vector_results = self._vector_search(vector_query, k=config.similarity_threshold)
        except Exception as e:
            logger.warning("[向量检索] 失败，降级仅使用关键词检索: %s", e)
            vector_results = []

        try:
            keyword_results = self._keyword_search(query, k=config.similarity_threshold)
        except Exception as e:
            logger.warning("[关键词检索] 失败，降级仅使用向量检索: %s", e)
            keyword_results = []

        logger.info("[向量检索] 召回 %d 条", len(vector_results))
        logger.info("[关键词检索] 召回 %d 条", len(keyword_results))

        fused = self._rrf_fusion(vector_results, keyword_results, top_n=getattr(config, "final_top_k", 10))

        logger.info("[RRF融合] 最终 %d 条", len(fused))

        expanded = self._expand_to_parent_chunks(fused)
        logger.info("[Parent扩展] 最终 %d 条", len(expanded))

        return [
            Document(
                page_content=r.content,
                metadata={
                    "doc_id": r.doc_id,
                    "chunk_id": r.chunk_id,
                    "source": r.source,
                    "rrf_score": r.rrf_score,
                    "vector_rank": r.vector_rank,
                    "keyword_rank": r.keyword_rank,
                    "chunk_type": r.chunk_type,
                    "matched_chunk_id": r.matched_chunk_id,
                    "matched_chunk_type": r.matched_chunk_type,
                    "parent_id": r.parent_id,
                    "category": r.category,
                    "images": r.images or [],
                    "heading_path": r.heading_path,
                    "page": r.page,
                }
            )
            for r in expanded
        ]

    def debug_search(self, query: str, top_k: int = 10, enable_rerank: bool = True, vector_query: str = None) -> dict:
        """调试用：返回检索链路每一阶段的中间结果"""
        preview_len = getattr(config, "content_preview_length", 200)

        def _preview(content: str) -> str:
            if content is None:
                return ""
            return content[:preview_len]

        retrieve_k = max(top_k, getattr(config, "retrieve_k", config.similarity_threshold))

        vector_query = vector_query or query
        errors = {}
        try:
            vector_results = self._vector_search(vector_query, k=retrieve_k)
        except Exception as e:
            vector_results = []
            errors["vector_search"] = str(e)

        try:
            keyword_results = self._keyword_search(query, k=retrieve_k)
        except Exception as e:
            keyword_results = []
            errors["keyword_search"] = str(e)

        vector_payload = [
            {
                "doc_id": r["doc_id"],
                "chunk_id": r["chunk_id"],
                "source": r["source"],
                "score": r["score"],
                "rank": r["rank"],
                "chunk_type": r.get("chunk_type", ""),
                "parent_id": r.get("parent_id", ""),
                "content_preview": _preview(r["content"]),
            }
            for r in vector_results[:top_k]
        ]

        keyword_payload = [
            {
                "doc_id": r["doc_id"],
                "chunk_id": r["chunk_id"],
                "source": r["source"],
                "score": r["score"],
                "rank": r["rank"],
                "chunk_type": r.get("chunk_type", ""),
                "parent_id": r.get("parent_id", ""),
                "content_preview": _preview(r["content"]),
            }
            for r in keyword_results[:top_k]
        ]

        fused = self._rrf_fusion(vector_results, keyword_results, top_n=top_k)
        rrf_payload = [
            {
                "doc_id": r.doc_id,
                "chunk_id": r.chunk_id,
                "source": r.source,
                "rrf_score": r.rrf_score,
                "vector_rank": r.vector_rank,
                "keyword_rank": r.keyword_rank,
                "chunk_type": r.chunk_type,
                "parent_id": r.parent_id,
                "content_preview": _preview(r.content),
            }
            for r in fused
        ]

        expanded = self._expand_to_parent_chunks(fused)
        expanded_payload = [
            {
                "doc_id": r.doc_id,
                "chunk_id": r.chunk_id,
                "matched_chunk_id": r.matched_chunk_id,
                "matched_chunk_type": r.matched_chunk_type,
                "chunk_type": r.chunk_type,
                "parent_id": r.parent_id,
                "source": r.source,
                "rrf_score": r.rrf_score,
                "category": r.category,
                "images": r.images or [],
                "heading_path": r.heading_path,
                "page": r.page,
                "content_preview": _preview(r.content),
            }
            for r in expanded
        ]

        rerank_payload = []
        if enable_rerank and expanded:
            try:
                from services.rerank import _reranker
                expanded_docs = [
                    Document(
                        page_content=r.content,
                        metadata={
                            "doc_id": r.doc_id,
                            "chunk_id": r.chunk_id,
                            "source": r.source,
                            "rrf_score": r.rrf_score,
                            "vector_rank": r.vector_rank,
                            "keyword_rank": r.keyword_rank,
                            "chunk_type": r.chunk_type,
                            "matched_chunk_id": r.matched_chunk_id,
                            "matched_chunk_type": r.matched_chunk_type,
                            "parent_id": r.parent_id,
                            "category": r.category,
                            "images": r.images or [],
                            "heading_path": r.heading_path,
                            "page": r.page,
                        }
                    )
                    for r in expanded
                ]
                reranked_docs = _reranker.rerank(query, expanded_docs)
                rerank_payload = [
                    {
                        "doc_id": d.metadata.get("doc_id"),
                        "chunk_id": d.metadata.get("chunk_id"),
                        "matched_chunk_id": d.metadata.get("matched_chunk_id"),
                        "matched_chunk_type": d.metadata.get("matched_chunk_type"),
                        "chunk_type": d.metadata.get("chunk_type"),
                        "parent_id": d.metadata.get("parent_id"),
                        "source": d.metadata.get("source"),
                        "category": d.metadata.get("category"),
                        "images": d.metadata.get("images") or [],
                        "heading_path": d.metadata.get("heading_path"),
                        "page": d.metadata.get("page"),
                        "rrf_score": d.metadata.get("rrf_score"),
                        "rerank_score": d.metadata.get("rerank_score"),
                        "content_preview": _preview(d.page_content),
                    }
                    for d in reranked_docs
                ]
            except Exception as e:
                logger.warning("[debug_search] rerank failed: %s", e)
                errors["rerank"] = str(e)
                rerank_payload = []

        return {
            "query": query,
            "vector_query": vector_query,
            "errors": errors,
            "top_k": top_k,
            "enable_rerank": enable_rerank,
            "vector_results": vector_payload,
            "keyword_results": keyword_payload,
            "rrf_results": rrf_payload,
            "expanded_results": expanded_payload,
            "rerank_results": rerank_payload,
        }

    def close(self):
        self.pg_conn.close()


# ============ 测试 ============

def _loads_json(raw, default):
    if raw in (None, ""):
        return default
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(raw)
    except Exception:
        return default


if __name__ == "__main__":
    from langchain_community.embeddings import DashScopeEmbeddings

    embedding = DashScopeEmbeddings(model="text-embedding-v1")
    service = VectorStoreService(embedding)

    query = "尺码推荐"
    results = service.hybrid_retrieve(query)

    print(f"\n查询: '{query}'")
    for i, doc in enumerate(results, 1):
        print(f"\n{i}. score={doc.metadata['rrf_score']:.4f}")
        print(f"   doc_id={doc.metadata['doc_id']}")
        print(f"   chunk_id={doc.metadata['chunk_id']}")
        print(f"   source={doc.metadata['source']}")
        print(f"   content={doc.page_content[:80]}...")

    service.close()
