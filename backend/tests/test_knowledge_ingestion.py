from app.knowledge_base import documents


def test_fingerprint_is_stable_and_preserves_content_differences():
    fingerprint = getattr(documents, "chunk_fingerprint", None)
    assert fingerprint is not None
    original = fingerprint("配送", "运费", "1.5 元。")
    assert len(original) == 64
    assert original == fingerprint("配送", "运费", "1.5 元。")
    for values in [("配送规则", "运费", "1.5 元。"), ("配送", "邮费", "1.5 元。"),
                   ("配送", "运费", "15 元。"), ("配送", "运费", "1.5 元")]:
        assert fingerprint(*values) != original
    assert fingerprint("a|b", "c", "d") != fingerprint("a", "b|c", "d")


def test_fingerprint_has_required_column_and_file_scoped_unique_index():
    from app.db.models import KnowledgeChunk
    table = KnowledgeChunk.__table__
    assert "fingerprint" in table.c
    assert table.c.fingerprint.nullable is False
    index = next(index for index in table.indexes if index.name == "uq_knowledge_chunks_source_file_fingerprint")
    assert index.unique
    assert list(index.columns.keys()) == ["source_file", "fingerprint"]
