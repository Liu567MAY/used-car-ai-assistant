"""
知识库
"""
import hashlib
import os
import shutil
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from models.md5 import Md5Record
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config.rag_conf as config
import psycopg2
from psycopg2.extras import Json, execute_values
import jieba
from services import file_parser
from services.chunk_builder import structural_chunk


async def check_md5(md5_str: str, db: AsyncSession):
    result = await db.execute(select(Md5Record).filter(Md5Record.md5_id == md5_str))
    return result.scalar_one_or_none() is not None

async def save_md5(md5_str: str, db: AsyncSession):
    existing = await check_md5(md5_str, db)
    if not existing:
        md5_record = Md5Record(md5_id=md5_str)
        db.add(md5_record)
        await db.commit()
def get_string_md5(input_str: str, encoding='utf-8'):
    str_bytes = input_str.encode(encoding=encoding)
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    md5_hex = md5_obj.hexdigest()
    return md5_hex


def get_bytes_md5(content: bytes):
    md5_obj = hashlib.md5()
    md5_obj.update(content)
    return md5_obj.hexdigest()


class KnowledgeBaseService(object):

    def __init__(self):
        self.embedding = DashScopeEmbeddings(model="text-embedding-v1")

        self.chroma = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )

        # PG 连接
        self.pg_conn = psycopg2.connect(
            host=config.pg_host,
            port=config.pg_port,
            dbname=config.pg_database,
            user=config.pg_user,
            password=config.pg_password,
        )
        self.pg_conn.set_client_encoding('UTF8')  # ← 新增

        #原有切块
        # self.spliter = RecursiveCharacterTextSplitter(
        #     chunk_size=config.chunk_size,
        #     chunk_overlap=config.chunk_overlap,
        #     separators=config.separators,
        #     length_function=len,
        # )

        # 大切块器
        self.big_spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.big_chunk_size,
            chunk_overlap=config.big_chunk_overlap,
            separators=config.separators,
            length_function=len,
        )

        # 小切块器
        self.small_spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.small_chunk_size,
            chunk_overlap=config.small_chunk_overlap,
            separators=config.separators,
            length_function=len,
        )

        # 初始化 PG 表
        self._init_pg_table()

    def _init_pg_table(self):
        with self.pg_conn.cursor() as cur:
            cur.execute("""
                   CREATE TABLE IF NOT EXISTS doc_index (
                    chunk_id    TEXT PRIMARY KEY,
                    doc_id      TEXT NOT NULL,
                    content     TEXT NOT NULL,
                    content_tsv TSVECTOR,
                    source      TEXT,
                    chunk_type  TEXT,        -- 新增：'big' 或 'small'
                    parent_id   TEXT,        -- 新增：小切块指向大切块ID
                    category    TEXT,
                    images      JSONB DEFAULT '[]'::jsonb,
                    heading_path TEXT,
                    page        INTEGER DEFAULT 0,
                    create_time TIMESTAMP,
                    operator    TEXT
                );
                ALTER TABLE doc_index ADD COLUMN IF NOT EXISTS category TEXT;
                ALTER TABLE doc_index ADD COLUMN IF NOT EXISTS images JSONB DEFAULT '[]'::jsonb;
                ALTER TABLE doc_index ADD COLUMN IF NOT EXISTS heading_path TEXT;
                ALTER TABLE doc_index ADD COLUMN IF NOT EXISTS page INTEGER DEFAULT 0;
                CREATE INDEX IF NOT EXISTS idx_doc_tsv 
                    ON doc_index USING GIN(content_tsv);
            """)
            self.pg_conn.commit()

    def _pg_insert_chunks(self, small_chunks: list[str],
                          parent_map: list[int],
                          big_chunks: list[str],
                          doc_id: str,
                          metadata: dict):
        records = []

        # 存大切块
        for i, big_chunk in enumerate(big_chunks):
            chunk_id = f"{doc_id}_big_{i}"
            tokenized = " ".join(jieba.cut(big_chunk))
            records.append((
                chunk_id,
                doc_id,
                big_chunk,
                tokenized,
                metadata.get("source", ""),
                "big",  # chunk_type
                None,  # parent_id
                metadata.get("category", "general"),
                Json([]),
                "",
                0,
                metadata.get("create_time", datetime.now()),
                metadata.get("operator", ""),
            ))

        # 存小切块
        for i, (small_chunk, big_idx) in enumerate(zip(small_chunks, parent_map)):
            chunk_id = f"{doc_id}_small_{i}"
            parent_id = f"{doc_id}_big_{big_idx}"
            tokenized = " ".join(jieba.cut(small_chunk))
            records.append((
                chunk_id,
                doc_id,
                small_chunk,
                tokenized,
                metadata.get("source", ""),
                "small",  # chunk_type
                parent_id,  # parent_id
                metadata.get("category", "general"),
                Json([]),
                "",
                0,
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
    async def upload_by_str(self, data: str, filename, db: AsyncSession):
        md5_hex = get_string_md5(data)

        if await check_md5(md5_hex, db):
            return "[跳过]内容已经存在知识库中"

        #原来的切法
        # if len(data) > config.max_split_char_number:
        #     knowledge_chunks = self.spliter.split_text(data)
        # else:
        #     knowledge_chunks = [data]


        # 先切大切块
        if len(data) > config.max_split_char_number:
            big_chunks = self.big_spliter.split_text(data)
        else:
            big_chunks = [data]

        # 再切小切块
        all_small_chunks = []
        parent_map = []
        for big_idx, big_chunk in enumerate(big_chunks):
            small_chunks = self.small_spliter.split_text(big_chunk)
            all_small_chunks.extend(small_chunks)
            parent_map.extend([big_idx] * len(small_chunks))

        knowledge_chunks = all_small_chunks  # 向量库只存小切块


        chunk_ids = [f"{md5_hex}_{i}" for i in range(len(knowledge_chunks))]

        # 手动计算 embeddings
        embeddings = self.embedding.embed_documents(knowledge_chunks)
        # 用底层 collection 直接写入，加上 metadatas
        collection = self.chroma._collection
        collection.add(
            ids=chunk_ids,
            documents=knowledge_chunks,
            embeddings=embeddings,
            metadatas=[{"source": filename}] * len(chunk_ids),  # ← 新增
        )

        # 同步写入 PG
        self._pg_insert_chunks(all_small_chunks, parent_map, big_chunks, md5_hex, {
            "source": filename,
            "create_time": datetime.now(),
            "operator": "小曹",
        })

        await save_md5(md5_hex, db)
        return "[成功]内容已经成功载入向量库和全文检索库"
