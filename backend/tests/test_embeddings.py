from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.core import embeddings


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def client(monkeypatch):
    client = SimpleNamespace(
        embeddings=SimpleNamespace(create=AsyncMock()), close=AsyncMock()
    )
    monkeypatch.setattr(embeddings, "_CLIENT", client)
    return client


def result(index, value=0.5, dimensions=1024):
    return SimpleNamespace(index=index, embedding=[value] * dimensions)


@pytest.mark.anyio
async def test_batch_preserves_input_order_and_configuration(client):
    client.embeddings.create.return_value = SimpleNamespace(
        data=[result(1, 0.2), result(0, 0.1)]
    )
    vectors = await embeddings.embed_texts(["运费说明", "退货政策"])
    assert vectors == [[0.1] * 1024, [0.2] * 1024]
    client.embeddings.create.assert_awaited_once_with(
        model=embeddings.settings.embed_model,
        input=["运费说明", "退货政策"],
        dimensions=embeddings.settings.embed_dimensions,
        encoding_format="float",
    )


@pytest.mark.anyio
async def test_query_returns_one_vector(client):
    client.embeddings.create.return_value = SimpleNamespace(data=[result(0)])
    assert await embeddings.embed_query("邮费是多少？") == [0.5] * 1024
    assert client.embeddings.create.call_args.kwargs["input"] == ["邮费是多少？"]


@pytest.mark.anyio
async def test_empty_batch_does_not_call_service(client):
    assert await embeddings.embed_texts([]) == []
    client.embeddings.create.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("text", ["", " \n\t"])
async def test_blank_query_is_rejected(client, text):
    with pytest.raises(ValueError, match="空白"):
        await embeddings.embed_query(text)
    client.embeddings.create.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("data", [
    [],
    [result(0)],
    [result(0), result(0)],
    [result(0), result(2)],
    [result(0), result(1, dimensions=3)],
    [result(0), result(1, value=float("nan"))],
    [result(0), result(1, value=float("inf"))],
])
async def test_invalid_response_is_rejected(client, data):
    client.embeddings.create.return_value = SimpleNamespace(data=data)
    with pytest.raises(ValueError, match="Embedding"):
        await embeddings.embed_texts(["运费", "退货"])


@pytest.mark.anyio
async def test_upstream_error_is_not_hidden(client):
    client.embeddings.create.side_effect = TimeoutError("服务超时")
    with pytest.raises(TimeoutError, match="服务超时"):
        await embeddings.embed_query("邮费")


@pytest.mark.anyio
async def test_client_is_reused_and_can_be_closed(monkeypatch):
    first = SimpleNamespace(close=AsyncMock())
    second = SimpleNamespace(close=AsyncMock())
    factory = Mock(side_effect=[first, second])
    monkeypatch.setattr(embeddings, "_CLIENT", None)
    monkeypatch.setattr(embeddings, "AsyncOpenAI", factory)
    assert embeddings._client() is first
    assert embeddings._client() is first
    factory.assert_called_once_with(
        api_key=embeddings.settings.chat_api_key,
        base_url=embeddings.settings.embed_base_url,
        timeout=30.0,
        max_retries=2,
    )
    await embeddings.close_client()
    first.close.assert_awaited_once()
    await embeddings.close_client()
    assert embeddings._client() is second
    await embeddings.close_client()
