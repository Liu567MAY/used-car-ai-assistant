from fastapi import APIRouter, UploadFile, HTTPException, File, Depends, Form
from pydantic import BaseModel
from sqlalchemy.orm import Session

from config.db_conf import get_db
from services.knowledge_base_plan02 import Plan02KnowledgeBaseService, UploadIndexingError
from utils import response

router = APIRouter(prefix="/api/rag", tags={"RAG"})


#知识库内容上传
@router.post("/upload")
async def upload_txt_file(
        file: UploadFile = File(...),
        category: str = Form("general"),
        db: Session = Depends(get_db)
):
    """上传 TXT/PDF/DOCX 文件到知识库"""

    content = await file.read()

    kb_service = Plan02KnowledgeBaseService()
    try:
        result = await kb_service.upload_file(content, file.filename, db, category=category)
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="TXT 文件必须使用 UTF-8 编码")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except UploadIndexingError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return (response.success_response(
        message="上传成功",
        data={
        "file_name": file.filename,
        "file_size_kb": round(len(content) / 1024, 2),
        "category": category,
        "result": result
    }))


# ============ debug-search ============

class DebugSearchRequest(BaseModel):
    query: str
    top_k: int = 10
    enable_rerank: bool = True


_vector_service = None


def _get_vector_service():
    """懒加载 VectorStoreService 单例，避免应用启动时强依赖 PG / Chroma"""
    global _vector_service
    if _vector_service is None:
        from langchain_community.embeddings import DashScopeEmbeddings
        import config.rag_conf as rag_config
        from services.vector_stores import VectorStoreService

        _vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=rag_config.embedding_model_name)
        )
    return _vector_service


@router.post("/debug-search")
async def debug_search(request: DebugSearchRequest):
    """RAG 检索链路调试接口：返回向量 / 关键词 / RRF / Parent扩展 / Rerank 各阶段中间结果"""
    query = (request.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    if request.top_k <= 0 or request.top_k > 100:
        raise HTTPException(status_code=400, detail="top_k 必须在 1-100 之间")

    try:
        service = _get_vector_service()
        from services.query_rewriter import QueryRewriter

        rewrite_result = QueryRewriter().rewrite(query)
        result = service.debug_search(
            query=rewrite_result["keyword_query"],
            top_k=request.top_k,
            enable_rerank=request.enable_rerank,
            vector_query=rewrite_result["search_query"],
        )
        result["query"] = query
        result["rewrite"] = rewrite_result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"debug-search failed: {e}")

    return response.success_response(message="success", data=result)
