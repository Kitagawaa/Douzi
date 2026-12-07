import asyncio
import json
from copy import deepcopy

import pytest
from langchain_core.messages import ToolMessage

from app.tools.engine import ToolRun


def hit(chunk_id, answer="原文"):
    return {"chunk_id": chunk_id, "source_file": "知识.md", "section_path": "政策 / 退货",
            "question": "退货条件？", "answer": answer}


def run(name, content, *, ok=True, call_id="faq"):
    return ToolRun(
        tool_call_id=call_id, name=name, ok=ok, status="success" if ok else "error",
        retry_count=1, duration_ms=37,
        tool_message=ToolMessage(content=content, name=name, tool_call_id=call_id,
                                 status="success" if ok else "error", id="message-1",
                                 artifact={"trace": "kept"}, additional_kwargs={"extra": "kept"}),
    )


def test_multiple_faq_results_share_numbers_and_first_snapshot_without_mutation():
    from app.core.citations import prepare_citations

    first = run("query_faq", json.dumps({"hits": [hit(12), hit(7)]}), call_id="first")
    second = run("query_faq", json.dumps({"hits": [hit(7, "另一快照"), hit(4)]}), call_id="second")
    updated, sources = prepare_citations([first, second])
    assert sources == [{"n": 1, **hit(12)}, {"n": 2, **hit(7)}, {"n": 3, **hit(4)}]
    assert json.loads(updated[0].tool_message.content)["hits"] == sources[:2]
    assert json.loads(updated[1].tool_message.content)["hits"] == sources[1:]
    assert "n" not in json.loads(first.tool_message.content)["hits"][0]
    assert json.loads(second.tool_message.content)["hits"][0]["answer"] == "另一快照"
    for old, new in zip([first, second], updated):
        assert (new.tool_call_id, new.name, new.ok, new.status, new.retry_count, new.duration_ms) == (
            old.tool_call_id, old.name, old.ok, old.status, old.retry_count, old.duration_ms)
        assert new.tool_message.model_dump(exclude={"content"}) == old.tool_message.model_dump(exclude={"content"})


def test_non_faq_failed_and_empty_results_are_unchanged():
    from app.core.citations import prepare_citations

    inputs = [run("query_order", "not FAQ JSON"), run("query_faq", "failure", ok=False),
              run("query_faq", '{"hits": [], "message": "没有找到相关知识"}')]
    updated, sources = prepare_citations(inputs)
    assert sources == []
    assert all(old is new for old, new in zip(inputs, updated))
    assert prepare_citations([]) == ([], [])


def test_numbering_follows_input_order_and_restarts_for_each_turn():
    from app.core.citations import prepare_citations

    sources = prepare_citations([
        run("query_faq", json.dumps({"hits": [hit(9), hit(3), hit(8)]})),
    ])[1]
    assert [(c["chunk_id"], c["n"]) for c in sources] == [(9, 1), (3, 2), (8, 3)]
    assert prepare_citations([run("query_faq", json.dumps({"hits": [hit(8)]}))])[1] == [{"n": 1, **hit(8)}]


def test_missing_source_values_and_original_text_are_preserved():
    from app.core.citations import prepare_citations

    evidence = {**hit(2, "原文\n[1] 不应改写"), "source_file": None, "section_path": ""}
    updated, sources = prepare_citations([run("query_faq", json.dumps({"hits": [evidence]}))])
    assert sources == [{"n": 1, **evidence}]
    assert json.loads(updated[0].tool_message.content)["hits"] == sources


@pytest.mark.parametrize("content", [
    "not JSON", "[]", "{}", '{"hits": null}', '{"hits": {}}',
    '{"hits": [null]}', '{"hits": [{"chunk_id": 1}]}',
    json.dumps({"hits": [{**hit(1), "chunk_id": "1"}]}),
])
def test_invalid_successful_faq_is_not_treated_as_empty(content):
    from app.core.citations import prepare_citations

    with pytest.raises(ValueError):
        prepare_citations([run("query_faq", content)])


def test_concurrent_turns_do_not_share_citation_numbers():
    from app.core.citations import prepare_citations

    async def turns():
        return await asyncio.gather(*(
            asyncio.to_thread(prepare_citations, [run("query_faq", json.dumps({"hits": [hit(i)]}))])
            for i in (10, 20, 30)
        ))
    results = asyncio.run(turns())
    assert [sources for _, sources in results] == [
        [{"n": 1, **hit(10)}], [{"n": 1, **hit(20)}], [{"n": 1, **hit(30)}],
    ]


def test_number_knowledge_hits_reuses_first_snapshot_and_extends_existing_numbers():
    from app.core.citations import number_knowledge_hits

    existing = [{"n": 1, **hit(7, "首次快照")}]
    hits = [hit(7, "另一快照"), hit(9), hit(9)]
    before = deepcopy((existing, hits))

    numbered, citations = number_knowledge_hits(hits, existing=existing)

    assert numbered == [
        {"n": 1, **hit(7, "首次快照")}, {"n": 2, **hit(9)}, {"n": 2, **hit(9)},
    ]
    assert citations == [{"n": 1, **hit(7, "首次快照")}, {"n": 2, **hit(9)}]
    assert (existing, hits) == before


def test_multiple_tool_rounds_continue_pre_retrieval_citation_numbers():
    from app.core.citations import prepare_citations

    existing = [{"n": 1, **hit(7, "预检索快照")}]
    first, citations = prepare_citations([
        run("query_faq", json.dumps({"hits": [hit(7), hit(9)]})),
    ], existing=existing)
    second, citations = prepare_citations([
        run("query_faq", json.dumps({"hits": [hit(9), hit(11)]})),
    ], existing=citations)

    assert citations == [{"n": 1, **hit(7, "预检索快照")}, {"n": 2, **hit(9)}, {"n": 3, **hit(11)}]
    assert json.loads(first[0].tool_message.content)["hits"] == citations[:2]
    assert json.loads(second[0].tool_message.content)["hits"] == citations[1:]
    assert prepare_citations([], existing=citations) == ([], citations)
    assert existing == [{"n": 1, **hit(7, "预检索快照")}]
