"""调用 Embedding 服务，将知识文本或用户问题转换为向量。"""

import math

from openai import AsyncOpenAI

from app.common.config import settings


_CLIENT: AsyncOpenAI | None = None


def _client() -> AsyncOpenAI:
    """首次使用时创建客户端，同一事件循环内复用连接池。"""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = AsyncOpenAI(
            api_key=settings.chat_api_key,
            base_url=settings.embed_base_url,
            timeout=30.0,
            max_retries=2,
        )
    return _CLIENT


async def close_client() -> None:
    """由应用退出钩子或脚本 finally 调用，在事件循环关闭前释放连接。"""
    global _CLIENT
    client, _CLIENT = _CLIENT, None
    if client is not None:
        await client.close()


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量向量化，返回顺序与输入一致；异常响应不交给后续入库。"""
    if not texts:
        return []
    # 不静默删除空白项，避免改变输入文本与返回向量的对应关系。
    if any(not text.strip() for text in texts):
        raise ValueError("Embedding 输入不能包含空白文本。")

    response = await _client().embeddings.create(
        model=settings.embed_model,
        input=texts,
        dimensions=settings.embed_dimensions,
        encoding_format="float",  # 以浮点数数组返回向量，而不是 Base64 字符串。
    )
    # 一段文本应返回一条向量；这里检查条数，不是每条向量的维度。
    if len(response.data) != len(texts):
        raise ValueError("Embedding 返回向量数量与输入数量不一致。")

    # 服务端用 index 标明对应的输入下标；按它排序，恢复输入顺序。
    items = sorted(response.data, key=lambda item: item.index)
    # 排序后应恰好是 0、1、…、N-1，不能出现重复或越界编号。
    if [item.index for item in items] != list(range(len(texts))):
        raise ValueError("Embedding 返回的向量索引重复或越界。")

    # 从每条结果中取出向量：vectors[i] 对应 texts[i]，每条包含 1024 个数字。
    vectors = [item.embedding for item in items]
    for vector in vectors:
        if len(vector) != settings.embed_dimensions:
            raise ValueError(
                f"Embedding 向量维度错误：期望 {settings.embed_dimensions}，"
                f"实际 {len(vector)}。"
            )
        # NaN 和正负无穷大不能用于正常的向量相似度计算。
        if any(not math.isfinite(value) for value in vector):
            raise ValueError("Embedding 向量包含非有限数值。")
    return vectors


async def embed_query(text: str) -> list[float]:
    """向量化一个用户问题，复用批量接口。"""
    # 包装成单元素列表，复用批量处理与校验，再取出唯一的一条向量。
    return (await embed_texts([text]))[0]
