import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.knowledge_base import retrieval
from app.tools.engine import execute_tool_calls
from app.tools.registry import get_tool_spec


def search_result(hits):
    return retrieval.RetrievalResult(
        hits, "matched" if hits else "no_hit", .9 if hits else None, .3, hits,
    )


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_knowledge_tool_is_registered_with_read_only_policy():
    spec = get_tool_spec("query_faq")
    assert spec is not None
    assert spec.permission == "read"
    assert spec.timeout == 30
    assert spec.max_retries == 0
    assert spec.json_schema["required"] == ["keyword"]


@pytest.mark.anyio
async def test_knowledge_tool_preserves_source_metadata(monkeypatch):
    from app.tools.builtin.knowledge import query_faq

    search = AsyncMock(return_value=search_result([
        {"id": 1, "score": .7, "source_file": "配送.md", "section_path": "配送 / 运费",
         "questions": "运费", "answer": "满99元包邮"},
        {"id": 2, "score": .6, "source_file": "历史对话", "section_path": "历史问答 / 包邮",
         "questions": "运费与包邮", "answer": "未满10元运费"},
    ]))
    monkeypatch.setattr(retrieval, "search_knowledge_result", search)
    result = await query_faq.ainvoke({"keyword": " 邮费是多少？ "})
    assert result == {"hits": [
        {"chunk_id": 1, "source_file": "配送.md", "section_path": "配送 / 运费",
         "question": "运费", "answer": "满99元包邮"},
        {"chunk_id": 2, "source_file": "历史对话", "section_path": "历史问答 / 包邮",
         "question": "运费与包邮", "answer": "未满10元运费"},
    ]}
    search.assert_awaited_once_with("邮费是多少？")


@pytest.mark.anyio
async def test_no_hit_is_a_successful_tool_result(monkeypatch):
    monkeypatch.setattr(retrieval, "search_knowledge_result", AsyncMock(return_value=search_result([])))
    run, = await execute_tool_calls([
        {"name": "query_faq", "args": {"keyword": "无关问题"}, "id": "faq", "type": "tool_call"},
    ])
    assert run.ok
    content = json.loads(run.tool_message.content)
    assert content["hits"] == []
    assert content["message"]


@pytest.mark.anyio
@pytest.mark.parametrize('failure,code', [
    (ConnectionError('private upstream'), 'connection_error'),
    (TimeoutError('private upstream'), 'timeout'),
    (ValueError('private upstream'), 'execution_error'),
])
async def test_service_failure_is_an_error_and_not_retried(monkeypatch, failure, code):
    search = AsyncMock(side_effect=failure)
    monkeypatch.setattr(retrieval, "search_knowledge_result", search)
    run, = await execute_tool_calls([
        {"name": "query_faq", "args": {"keyword": "邮费"}, "id": "faq", "type": "tool_call"},
    ])
    assert not run.ok
    assert json.loads(run.tool_message.content)["error"]["code"] == code
    assert run.tool_message.artifact is None
    assert "private" not in run.tool_message.content
    search.assert_awaited_once()


@pytest.mark.anyio
async def test_blank_question_is_rejected_before_search(monkeypatch):
    from app.tools.builtin.knowledge import query_faq

    search = AsyncMock()
    monkeypatch.setattr(retrieval, "search_knowledge_result", search)
    with pytest.raises(ValidationError):
        await query_faq.ainvoke({"keyword": " "})
    search.assert_not_awaited()


@pytest.mark.anyio
async def test_evidence_order_places_best_at_ends(monkeypatch):
    from app.tools.builtin.knowledge import query_faq
    monkeypatch.setattr(retrieval, "search_knowledge_result", AsyncMock(return_value=search_result([
        {"id": i, "source_file": f"{i}.md", "section_path": f"章节{i}",
         "questions": str(i), "answer": "正文"} for i in range(1, 6)])))
    result = await query_faq.ainvoke({"keyword": "问题"})
    assert [(r["chunk_id"], r["source_file"], r["section_path"], r["question"])
            for r in result["hits"]] == [
        (i, f"{i}.md", f"章节{i}", str(i)) for i in (1, 3, 5, 4, 2)
    ]


@pytest.mark.anyio
async def test_disabled_rewrite_keeps_original_query(monkeypatch):
    from app.tools.builtin import knowledge
    from app.core import query_rewrite
    from app.tools.builtin.knowledge import query_faq
    monkeypatch.setattr(knowledge, 'QUERY_REWRITE_ENABLED', False)
    rewrite = AsyncMock()
    search = AsyncMock(return_value=search_result([]))
    monkeypatch.setattr(query_rewrite, 'rewrite', rewrite)
    monkeypatch.setattr(retrieval, 'search_knowledge_result', search)
    await query_faq.ainvoke({'keyword': ' 邮费咋算？ '})
    rewrite.assert_not_awaited()
    search.assert_awaited_once_with('邮费咋算？')


@pytest.mark.anyio
async def test_enabled_rewrite_passes_standard_and_expansion_once(monkeypatch):
    from app.tools.builtin import knowledge
    from app.core import query_rewrite
    from app.tools.builtin.knowledge import query_faq
    monkeypatch.setattr(knowledge, 'QUERY_REWRITE_ENABLED', True)
    rewrite = AsyncMock(return_value=query_rewrite.QueryRewriteResult(
        standard='运费如何计算？', expanded=['邮费', '配送费']))
    search = AsyncMock(return_value=search_result([{'id': i, 'source_file': f'{i}.md', 'section_path': f'章节{i}',
                                     'questions': str(i), 'answer': '正文'} for i in range(1, 6)]))
    monkeypatch.setattr(query_rewrite, 'rewrite', rewrite)
    monkeypatch.setattr(retrieval, 'search_knowledge_result', search)
    result = await query_faq.ainvoke({'keyword': ' 邮费咋算？ '})
    rewrite.assert_awaited_once_with('邮费咋算？')
    search.assert_awaited_once_with('运费如何计算？', bm25_text='运费如何计算？ 邮费 配送费')
    assert [h['question'] for h in result['hits']] == ['1', '3', '5', '4', '2']
    assert all(set(h) == {'chunk_id', 'source_file', 'section_path', 'question', 'answer'}
               for h in result['hits'])


@pytest.mark.anyio
async def test_rewrite_timeout_still_searches_original_question(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from app.tools.builtin import knowledge
    from app.core import query_rewrite
    from app.tools.builtin.knowledge import query_faq
    monkeypatch.setattr(knowledge, 'QUERY_REWRITE_ENABLED', True)
    factory = Mock()
    factory.return_value.with_structured_output.return_value = SimpleNamespace(
        ainvoke=AsyncMock(side_effect=TimeoutError()))
    monkeypatch.setattr(query_rewrite, 'ChatOpenAI', factory)
    search = AsyncMock(return_value=search_result([]))
    monkeypatch.setattr(retrieval, 'search_knowledge_result', search)
    result = await query_faq.ainvoke({'keyword': '邮费咋算？'})
    search.assert_awaited_once_with('邮费咋算？', bm25_text='邮费咋算？')
    assert result['hits'] == []
    factory.return_value.with_structured_output.return_value.ainvoke.assert_awaited_once()


@pytest.mark.anyio
async def test_enabled_rewrite_does_not_hide_search_failure(monkeypatch):
    from app.tools.builtin import knowledge
    from app.core import query_rewrite
    monkeypatch.setattr(knowledge, 'QUERY_REWRITE_ENABLED', True)
    rewrite = AsyncMock(return_value=query_rewrite.QueryRewriteResult(standard='运费多少？', expanded=[]))
    monkeypatch.setattr(query_rewrite, 'rewrite', rewrite)
    monkeypatch.setattr(retrieval, 'search_knowledge_result', AsyncMock(side_effect=ConnectionError('private endpoint')))
    run, = await execute_tool_calls([
        {'name': 'query_faq', 'args': {'keyword': '邮费咋算？'}, 'id': 'faq', 'type': 'tool_call'},
    ])
    assert not run.ok
    assert json.loads(run.tool_message.content)['error']['code'] == 'connection_error'
    rewrite.assert_awaited_once()


@pytest.mark.anyio
@pytest.mark.parametrize("metadata", [{}, {"source_file": None, "section_path": None}])
async def test_missing_source_metadata_keeps_original_evidence(monkeypatch, metadata):
    monkeypatch.setattr(retrieval, "search_knowledge_result", AsyncMock(return_value=search_result([
        {"id": 9, "questions": "原问题", "answer": "原文\n保持不变", **metadata},
    ])))
    run, = await execute_tool_calls([
        {"name": "query_faq", "args": {"keyword": "问题"}, "id": "faq", "type": "tool_call"},
    ])
    assert run.ok
    assert json.loads(run.tool_message.content) == {"hits": [
        {"chunk_id": 9, "source_file": None, "section_path": "",
         "question": "原问题", "answer": "原文\n保持不变"},
    ]}


@pytest.mark.anyio
@pytest.mark.parametrize('status,score,reason', [
    ('no_hit', None, '无有效召回证据'),
    ('low_score', .21, '最高精排分低于门槛'),
])
async def test_low_confidence_artifact_is_separate_from_content_and_citations(monkeypatch, status, score, reason):
    from app.core.citations import prepare_citations
    chunks = [] if status == 'no_hit' else [
        {'id': 7, 'source_file': '售后.md', 'section_path': '退货',
         'questions': '退货条件', 'answer': '待复盘原文', 'score': .21, 'rrf_score': .03},
    ]
    monkeypatch.setattr(retrieval, 'search_knowledge_result', AsyncMock(return_value=
        retrieval.RetrievalResult([], status, score, .3, chunks)))
    runs = await execute_tool_calls([
        {'name': 'query_faq', 'args': {'keyword': '退货'}, 'id': 'faq', 'type': 'tool_call'},
    ])
    run, = runs
    assert run.ok
    assert json.loads(run.tool_message.content) == {'hits': [], 'message': '没有找到相关知识'}
    assert run.tool_message.artifact == {'low_confidence': {
        'reason': reason, 'top_score': score, 'threshold': .3,
        'retrieved_chunks': [] if status == 'no_hit' else [
            {'chunk_id': 7, 'source_file': '售后.md', 'section_path': '退货',
             'question': '退货条件', 'answer': '待复盘原文', 'score': .21},
        ],
    }}
    updated, citations = prepare_citations(runs)
    assert citations == []
    assert updated[0].tool_message.artifact == run.tool_message.artifact
