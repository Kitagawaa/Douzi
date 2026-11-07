"""真实调用 Embedding 服务，验证模型、凭据和向量维度。"""

import asyncio

from openai import AsyncOpenAI

from app.common.config import settings


async def main() -> None:
    """生成一条测试向量，并检查返回维度。"""
    client = AsyncOpenAI(
        api_key=settings.chat_api_key,
        base_url=settings.embed_base_url,
        timeout=30.0,
    )

    response = await client.embeddings.create(
        model=settings.embed_model,
        input="邮费是多少？",
        dimensions=settings.embed_dimensions,
        encoding_format="float",
    )

    if not response.data:
        raise RuntimeError("Embedding 服务没有返回向量。")

    embedding = response.data[0].embedding
    actual_dimensions = len(embedding)

    print(f"模型：{response.model}")
    print(f"向量维度：{actual_dimensions}")
    print(f"向量前 5 项：{embedding[:5]}")

    if actual_dimensions != settings.embed_dimensions:
        raise RuntimeError(
            "Embedding 向量维度不正确："
            f"期望 {settings.embed_dimensions}，实际 {actual_dimensions}。"
        )

    print("Embedding 冒烟测试通过。")


if __name__ == "__main__":
    asyncio.run(main())

