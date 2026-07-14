import os
from datetime import datetime

import jieba
from psycopg2.extras import Json, execute_values
from sqlalchemy.ext.asyncio import AsyncSession

import config.rag_conf as config
from services import file_parser
from services.chunk_builder import structural_chunk
from services.knowledge_base import KnowledgeBaseService, check_md5, get_bytes_md5, save_md5


class UploadIndexingError(RuntimeError):
    pass


class Plan02KnowledgeBaseService(KnowledgeBaseService):
    async def upload_file(self, content: bytes, filename: str, db: AsyncSession, category: str = "general"):
        self._validate_upload(content, filename, category)
        doc_id = get_bytes_md5(content)

        if await check_md5(doc_id, db):
            return "[跳过]内容已经存在知识库中"

        ext = os.path.splitext(filename)[1].lower()
        if ext == ".txt":
            text = content.decode("utf-8")
            self._store_text_chunks(text, filename, doc_id, category)
        else:
            blocks = file_parser.parse(filename, content, doc_id)
            chunks = structural_chunk(blocks, config.big_chunk_size, config.small_chunk_size)
            if not chunks:
                raise ValueError("No text content extracted from uploaded file")
            self._store_structured_chunks(chunks, filename, doc_id, category)

        await save_md5(doc_id, db)
        return "[成功]内容已经成功载入向量库和全文检索库"

    def _validate_upload(self, content: bytes, filename: str, category: str):
        if not content:
            raise ValueError("Uploaded file is empty")
        ext = os.path.splitext(filename or "")[1].lower()
        if ext not in getattr(config, "supported_file_extensions", [".txt"]):
            raise ValueError(f"Unsupported file type: {ext}")
        max_bytes = getattr(config, "max_upload_file_size_mb", 50) * 1024 * 1024
        if len(content) > max_bytes:
            raise ValueError(f"Uploaded file exceeds {getattr(config, 'max_upload_file_size_mb', 50)}MB")
        if category not in getattr(config, "DOC_CATEGORIES", {"general": "通用"}):
            raise ValueError(f"Unsupported category: {category}")

    def _store_text_chunks(self, data: str, filename: str, doc_id: str, category: str):
        if len(data) > config.max_split_char_number:
            big_chunks = self.big_spliter.split_text(data)
        else:
            big_chunks = [data]

        small_chunks = []
        parent_map = []
        for big_idx, big_chunk in enumerate(big_chunks):
            children = self.small_spliter.split_text(big_chunk)
            small_chunks.extend(children)
            parent_map.extend([big_idx] * len(children))

        chunk_ids = [f"{doc_id}_small_{i}" for i in range(len(small_chunks))]
        metadatas = [
            {
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "source": filename,
                "category": category,
                "chunk_type": "small",
                "parent_id": f"{doc_id}_big_{parent_map[i]}",
                "images": "[]",
                "has_image": False,
            }
            for i, chunk_id in enumerate(chunk_ids)
        ]

        self._write_chroma_then_pg(
            ids=chunk_ids,
            documents=small_chunks,
            metadatas=metadatas,
            pg_writer=lambda: self._pg_insert_chunks(small_chunks, parent_map, big_chunks, doc_id, {
                "source": filename,
                "category": category,
                "create_time": datetime.now(),
                "operator": "system",
            }),
        )

    def _store_structured_chunks(self, chunks: list[dict], filename: str, doc_id: str, category: str):
        indexed_chunks = self._assign_structured_chunk_ids(chunks, doc_id)
        vector_chunks = [chunk for chunk in indexed_chunks if chunk["chunk_type"] == "small"]
        if not vector_chunks:
            vector_chunks = [chunk for chunk in indexed_chunks if chunk["chunk_type"] == "big"]

        documents = [chunk["content"] for chunk in vector_chunks]
        ids = [chunk["chunk_id"] for chunk in vector_chunks]
        metadatas = [
            {
                "doc_id": doc_id,
                "chunk_id": chunk["chunk_id"],
                "source": filename,
                "category": category,
                "chunk_type": chunk["chunk_type"],
                "parent_id": chunk.get("parent_id") or "",
                "heading_path": " > ".join(chunk.get("heading_path", [])),
                "page": int(chunk.get("page") or 0),
                "images": str(chunk.get("images", [])),
                "has_image": bool(chunk.get("images")),
            }
            for chunk in vector_chunks
        ]

        self._write_chroma_then_pg(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            pg_writer=lambda: self._pg_insert_structured_chunks(indexed_chunks, doc_id, {
                "source": filename,
                "category": category,
                "create_time": datetime.now(),
                "operator": "system",
            }),
        )

    def _write_chroma_then_pg(self, ids: list[str], documents: list[str], metadatas: list[dict], pg_writer):
        try:
            embeddings = self.embedding.embed_documents(documents)
        except Exception as exc:
            raise UploadIndexingError(f"embedding failed before database write: {exc}") from exc

        try:
            self.chroma._collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise UploadIndexingError(f"chroma write failed before pg write: {exc}") from exc

        try:
            pg_writer()
        except Exception as exc:
            self._rollback_chroma(ids)
            raise UploadIndexingError(f"pg write failed; chroma rollback completed: {exc}") from exc

    def _rollback_chroma(self, ids: list[str]):
        if not ids:
            return
        try:
            self.chroma._collection.delete(ids=ids)
        except Exception as exc:
            raise UploadIndexingError(f"pg write failed and chroma rollback failed: {exc}") from exc

    def _assign_structured_chunk_ids(self, chunks: list[dict], doc_id: str) -> list[dict]:
        big_idx_by_original_idx = {}
        big_count = 0
        small_count = 0
        indexed_chunks = []

        for original_idx, chunk in enumerate(chunks):
            item = dict(chunk)
            if item["chunk_type"] == "big":
                item["chunk_id"] = f"{doc_id}_big_{big_count}"
                item["parent_id"] = None
                big_idx_by_original_idx[original_idx] = item["chunk_id"]
                big_count += 1
            else:
                item["chunk_id"] = f"{doc_id}_small_{small_count}"
                item["parent_id"] = big_idx_by_original_idx.get(item.get("parent_idx"))
                small_count += 1
            indexed_chunks.append(item)
        return indexed_chunks

    def _pg_insert_structured_chunks(self, chunks: list[dict], doc_id: str, metadata: dict):
        records = []
        for chunk in chunks:
            content = chunk["content"]
            tokenized = " ".join(jieba.cut(content))
            records.append((
                chunk["chunk_id"],
                doc_id,
                content,
                tokenized,
                metadata.get("source", ""),
                chunk.get("chunk_type", ""),
                chunk.get("parent_id"),
                metadata.get("category", "general"),
                Json(chunk.get("images", [])),
                " > ".join(chunk.get("heading_path", [])),
                int(chunk.get("page") or 0),
                metadata.get("create_time", datetime.now()),
                metadata.get("operator", ""),
            ))

        with self.pg_conn.cursor() as cur:
            execute_values(cur, """
                INSERT INTO doc_index (
                    chunk_id, doc_id, content, content_tsv, source, chunk_type,
                    parent_id, category, images, heading_path, page, create_time, operator
                )
                VALUES %s
                ON CONFLICT (chunk_id) DO UPDATE SET
                    content = EXCLUDED.content,
                    content_tsv = EXCLUDED.content_tsv,
                    source = EXCLUDED.source,
                    chunk_type = EXCLUDED.chunk_type,
                    parent_id = EXCLUDED.parent_id,
                    category = EXCLUDED.category,
                    images = EXCLUDED.images,
                    heading_path = EXCLUDED.heading_path,
                    page = EXCLUDED.page,
                    create_time = EXCLUDED.create_time,
                    operator = EXCLUDED.operator
            """, records, template="(%s, %s, %s, to_tsvector('simple', %s), %s, %s, %s, %s, %s, %s, %s, %s, %s)")
            self.pg_conn.commit()
