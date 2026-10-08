import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, Response
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy.exc import SQLAlchemyError

from app.core.llm import get_chat_model
from app.db import knowledge_repository
from app.knowledge_base import ingestion, management, qa, retrieval, vector_store_status, vectorization
from app.knowledge_base.sources import list_source_materials, preview_source
from app.schemas.kb import (
    FileChunksResponse, KnowledgeAskResponse, KnowledgeFilesResponse, KnowledgeQueryRequest,
    KnowledgeSearchResponse, KnowledgeStatus, SourcePreviewResponse, SourcesResponse, UploadResult,
    VectorStoreAudit, VectorStoreStatus, VectorizeResult,
)


router = APIRouter(prefix="/api/kb", tags=["knowledge-base"])
logger = logging.getLogger(__name__)


@router.post("/ask", response_model=KnowledgeAskResponse)
async def ask_knowledge(req: KnowledgeQueryRequest, model: BaseChatModel = Depends(get_chat_model)) -> dict:
    """独立检索一次知识库并返回回答与召回依据。"""
    try:
        return await qa.answer_question(req.question, req.top_k, model)
    except Exception as exc:
        logger.exception("知识问答失败")
        raise HTTPException(status_code=502, detail="知识问答失败，请检查 Embedding、Milvus 和模型服务后重试。") from exc


@router.post("/search", response_model=KnowledgeSearchResponse)
async def search_knowledge(req: KnowledgeQueryRequest) -> dict:
    """只返回知识块召回结果，不调用回答模型。"""
    try:
        return {"references": await retrieval.search_knowledge(req.question, req.top_k)}
    except Exception as exc:
        logger.exception("知识检索失败")
        raise HTTPException(status_code=502, detail="知识检索失败，请检查 Embedding、Milvus 和 PostgreSQL 服务后重试。") from exc


@router.post("/upload", response_model=UploadResult)
async def upload_markdown(request: Request, filename: str = Query(), content_type: str = Query()) -> dict:
    """把 HTTP 上传请求交给知识库入库流程，并转换业务错误。"""
    try:
        return await ingestion.upload_markdown(filename, content_type, request.stream())
    except ingestion.MarkdownTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        logger.exception("Markdown 入库失败")
        raise HTTPException(status_code=503, detail="知识文件入库失败，请检查 PostgreSQL 服务。") from exc


@router.get("/files", response_model=KnowledgeFilesResponse)
async def get_files() -> dict:
    """查询 PostgreSQL 中已入库的知识文件清单。"""
    try:
        async with asyncio.timeout(5):
            return {"files": await knowledge_repository.list_knowledge_files()}
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503, detail="无法读取知识库数据，请检查 PostgreSQL 服务。",
        ) from exc


@router.get("/files/{source_file}/chunks", response_model=FileChunksResponse)
async def get_file_chunks(source_file: str) -> dict:
    """返回文件已保存的全部切块，不重新切分 Markdown。"""
    try:
        async with asyncio.timeout(5):
            chunks = await knowledge_repository.list_file_chunks(source_file)
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503, detail="无法读取知识库数据，请检查 PostgreSQL 服务。",
        ) from exc
    if not chunks:
        raise HTTPException(status_code=404, detail="知识文件不存在。")
    return {"source_file": source_file, "total": len(chunks), "chunks": chunks}


@router.delete("/files/{source_file}", status_code=204)
async def delete_file(source_file: str) -> Response:
    """删除一个知识文件的全部原文块及向量。"""
    try:
        await management.delete_knowledge_file(source_file)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="知识文件不存在。") from exc
    except SQLAlchemyError as exc:
        logger.exception("删除知识文件时 PostgreSQL 操作失败")
        raise HTTPException(status_code=503, detail="数据库操作失败；向量可能已删除，请检查后再操作。") from exc
    except Exception as exc:
        logger.exception("删除知识文件时 Milvus 操作失败")
        raise HTTPException(status_code=502, detail="删除向量失败，文件未删除；请检查 Milvus 服务后重试。") from exc
    return Response(status_code=204)


@router.delete("/files/{source_file}/chunks/{chunk_id}", status_code=204)
async def delete_file_chunk(source_file: str, chunk_id: int = Path(gt=0)) -> Response:
    """删除单个切块及向量，保留同文件其他块。"""
    try:
        await management.delete_knowledge_chunk(source_file, chunk_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="知识块不存在。") from exc
    except SQLAlchemyError as exc:
        logger.exception("删除知识块时 PostgreSQL 操作失败")
        raise HTTPException(status_code=503, detail="数据库操作失败；向量可能已删除，请检查后再操作。") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail="知识块前后关联不一致，未删除数据库原文。") from exc
    except Exception as exc:
        logger.exception("删除知识块时 Milvus 操作失败")
        raise HTTPException(status_code=502, detail="删除向量失败，知识块未删除；请检查 Milvus 服务。") from exc
    return Response(status_code=204)


@router.post("/vectorize", response_model=VectorizeResult)
async def vectorize_pending() -> dict:
    """复用脚本的 pending 补跑流程，完成后返回本次处理数。"""
    try:
        completed = await vectorization.vectorize_pending()
        return {"completed": completed}
    except Exception as exc:
        logger.exception("知识库向量化失败")
        raise HTTPException(
            status_code=502,
            detail="向量化失败，已完成的块保留。请检查 PostgreSQL、Milvus 和 Embedding 服务，再补跑待处理块。",
        ) from exc


@router.get("/status", response_model=KnowledgeStatus)
async def get_status() -> dict:
    """查询 PostgreSQL 状态；done 是回填状态，不代表已核对 Milvus 数据。"""
    try:
        async with asyncio.timeout(5):
            return await knowledge_repository.knowledge_status()
    except (SQLAlchemyError, OSError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503, detail="无法读取知识库状态，请检查 PostgreSQL 服务。",
        ) from exc


@router.get("/vector-status", response_model=VectorStoreStatus)
async def get_vector_status() -> dict:
    """只读核对 PostgreSQL 状态数与 Milvus 实际记录数。"""
    try:
        return await vector_store_status.get_status()
    except Exception as exc:
        logger.exception("向量库状态读取失败")
        raise HTTPException(status_code=502, detail="向量库状态读取失败，请检查 PostgreSQL 和 Milvus 服务。") from exc


@router.get("/vector-audit", response_model=VectorStoreAudit)
async def audit_vector_ids() -> dict:
    """按需读取两边的 ID 核对，不执行修复。"""
    try:
        return await vector_store_status.audit_ids()
    except Exception as exc:
        logger.exception("向量库 ID 核对失败")
        raise HTTPException(status_code=502, detail="向量库核对失败，请检查 PostgreSQL 和 Milvus 服务后重试。") from exc


@router.get("/sources", response_model=SourcesResponse)
def get_sources() -> dict:
    """只读材料清单；切块数按当前文件与切块规则计算，不代表已入库数。"""
    return {"sources": list_source_materials()}


@router.get("/preview", response_model=SourcePreviewResponse)
def get_preview(file: str) -> dict:
    """返回清单材料的原文与切块结果，不访问数据库或向量服务。"""
    try:
        return preview_source(file)
    except UnicodeError as exc:
        raise HTTPException(status_code=500, detail="材料读取失败，请检查 UTF-8 编码。") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="材料文件不存在。") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail="材料读取失败，请检查文件权限。") from exc
