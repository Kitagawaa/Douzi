from sqlalchemy.dialects.postgresql import JSONB

from app.db.base import Base
from app.db.models import Conversation, Message, Ticket


def test_metadata_contains_business_and_knowledge_tables() -> None:
    assert set(Base.metadata.tables) == {
        "conversations", "messages", "tickets", "knowledge_chunks", "qa_extraction_staging",
        "low_confidence_questions", "review_queue", "conversation_summaries", "tool_audit_logs", "eval_runs",
    }


def test_message_preserves_tool_call_protocol_fields() -> None:
    table = Message.__table__

    assert table.c.content.nullable is True
    assert isinstance(table.c.tool_calls.type, JSONB)
    assert table.c.tool_call_id.nullable is True
    assert next(iter(table.c.conversation_id.foreign_keys)).target_fullname == (
        "conversations.id"
    )


def test_ticket_number_is_the_ticket_primary_key() -> None:
    assert Ticket.__table__.primary_key.columns.keys() == ["ticket_no"]
    assert Conversation.__table__.c.id.primary_key is True
