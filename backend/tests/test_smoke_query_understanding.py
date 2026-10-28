from unittest.mock import AsyncMock

import pytest

from app.core import query_rewrite
from scripts import smoke_query_understanding as smoke


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.mark.anyio
async def test_smoke_uses_formal_rewrite_and_keeps_manual_review(monkeypatch):
    rewrite = AsyncMock(return_value=query_rewrite.QueryRewriteResult(standard='运费如何计算？', expanded=['邮费']))
    monkeypatch.setattr(query_rewrite, 'rewrite', rewrite)
    report = await smoke.run([dict(question='邮费咋算？', review='检查意图')])
    rewrite.assert_awaited_once_with('邮费咋算？')
    assert report['results'][0]['standard'] == '运费如何计算？'
    assert report['results'][0]['manual_review'] == 'pending'
    assert report['fallback_count'] == 0
