from fastapi import APIRouter, HTTPException

from app.knowledge_base.sources import list_source_materials, preview_source
from app.schemas.kb import SourcePreviewResponse, SourcesResponse


router = APIRouter(prefix="/api/kb", tags=["knowledge-base"])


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
