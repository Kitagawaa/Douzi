"""调用硅基流动精排接口；下标始终对应传入的候选文本。"""

import math

import httpx

from app.common.config import settings


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=30.0)


async def rerank(query: str, documents: list[str], top_n: int = 10) -> list[dict]:
    """返回按相关性降序排列的 index / relevance_score，不修改候选正文。"""
    if not query.strip() or any(not text.strip() for text in documents):
        raise ValueError("Rerank 问题和候选正文不能是空白文本。")
    if type(top_n) is not int or top_n < 1:
        raise ValueError("Rerank top_n 必须是正整数。")
    if not documents:
        return []
    limit = min(top_n, len(documents))
    # 使用专用 rerank 接口，复用账号 Key；上下文管理器保证异常时也释放连接。
    async with _client() as client:
        response = await client.post(
            f"{settings.rerank_base_url.rstrip('/')}/rerank",
            headers={"Authorization": f"Bearer {settings.chat_api_key}"},
            json={"model": settings.rerank_model, "query": query.strip(),
                  "documents": documents, "top_n": limit, "return_documents": False},
        )
        response.raise_for_status()
    payload = response.json()
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list) or len(results) != limit:
        raise ValueError("Rerank 返回结果数量不符。")
    seen = set()
    ranked = []
    for item in results:
        index = item.get("index") if isinstance(item, dict) else None
        score = item.get("relevance_score") if isinstance(item, dict) else None
        # 错误下标可能把分数配给另一条知识，不能静默接受或丢弃。
        if type(index) is not int or not 0 <= index < len(documents) or index in seen:
            raise ValueError("Rerank 返回下标重复或越界。")
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError("Rerank 返回分数无效。")
        seen.add(index)
        ranked.append({"index": index, "relevance_score": float(score)})
    return sorted(ranked, key=lambda item: item["relevance_score"], reverse=True)
