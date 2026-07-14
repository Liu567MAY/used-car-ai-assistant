# ---------------------------------------------------------------
# 检索方案：PostgreSQL tsvector + Chroma 向量 + RRF + DashScope rerank
#
# 为什么不上 BM25 / Elasticsearch：
#   1. 当前知识库规模小（~50 文档），tsvector + GIN 索引性能足够
#   2. 语料为 AI 生成，缺乏真实词频分布，BM25 的 IDF 优势难以发挥
#   3. 单 PG 部署更简单，无需额外组件（无 JVM、无独立服务、无数据同步）
#
# 后续优化优先级（不用换 tsvector）：
#   - 扩充 KEYWORD_STOP_WORDS（services/vector_stores.py）
#   - jieba.add_word() 加领域词典（如 "过户费"、"准新车"）
#   - 给 PG 加 keywords 字段存同义词（解决"质保↔售后保障"这类）
#   - 调 RRF 的 k 常数 / rerank 的 top_n
#
# 什么时候才考虑换：
#   - 文档量 > 10w 且有真实用户 query 数据
#   - 上 paradedb (PG 内 BM25)，最后才考虑 Elasticsearch
# ---------------------------------------------------------------

# PostgreSQL 配置
pg_host = "localhost"
pg_port = 5432
pg_database = "used_car_knowledge"
pg_user = "postgres"
pg_password = "123456"


collection_name = "rag"
persist_directory = "./chorma_db"

#spliter
"""原来的效果"""
# chunk_size = 1000
# chunk_overlap = 100
# separators = ["\n\n","\n",".","!","?","。","！","？"," ",""]
# max_split_char_number = 1000
#
# similarity_threshold = 100 #检索返回匹配的文档数量

# 大切块配置
big_chunk_size = 2000
big_chunk_overlap = 200

# 小切块配置
small_chunk_size = 500
small_chunk_overlap = 50

# 原有配置保留
chunk_size = 1000
chunk_overlap = 100
separators = ["\n\n","\n",".","!","?","。","！","？"," ",""]
max_split_char_number = 1000

retrieve_k = 100
similarity_threshold = retrieve_k
rrf_k = 60
final_top_k = 10
rerank_top_n = 3
parent_context_enabled = True
keyword_fallback_enabled = True
content_preview_length = 200

# 模型配置
embedding_model_name = "text-embedding-v1"
chat_model_name = "deepseek-chat"

# Plan02 file parsing
max_upload_file_size_mb = 50
supported_file_extensions = [".txt", ".pdf", ".docx"]
image_save_dir = "./uploaded_images"

DOC_CATEGORIES = {
    "general": "通用",
    "maintenance": "维修保养",
    "purchase": "购车指南",
    "policy": "政策法规",
    "model": "车型百科",
    "case": "维修案例",
    "faq": "常见问答",
}

# Plan02 query rewrite
hyde_enabled = True
