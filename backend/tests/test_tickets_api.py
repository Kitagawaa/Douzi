from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete, select

from app.db import conversation_repository
from app.db.models import Conversation, Ticket
from app.db.session import engine, get_session
from main import app


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.fixture
async def ticket_client():
    conversation = await conversation_repository.create_conversation(f'ticket-test-{uuid4().hex}')
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
            yield client, conversation
    finally:
        async with get_session() as session:
            await session.execute(delete(Ticket).where(Ticket.conversation_id == conversation.id))
            await session.execute(delete(Conversation).where(Conversation.id == conversation.id))
        await engine.dispose()


@pytest.mark.anyio
@pytest.mark.parametrize('ticket_type', ['退款', '售后', '投诉', '咨询'])
async def test_submission_persists_ticket_and_keeps_conversation(ticket_client, ticket_type):
    client, conversation = ticket_client
    payload = {'user_id':conversation.user_id, 'conversation_id':conversation.id,
               'ticket_type':ticket_type, 'description':'饮水机不出水，请跟进。'}
    if ticket_type in ('退款', '售后'):
        payload['order_id'] = '1001'
    if ticket_type == '退款':
        payload['reason'] = '质量问题'
    response = await client.post('/api/tickets', json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data['status'] == '待处理'
    saved = await conversation_repository.get_ticket(data['ticket_no'])
    assert saved.conversation_id == conversation.id
    assert saved.ticket_type == ticket_type
    assert '饮水机不出水' in saved.description
    if 'order_id' in payload:
        assert '1001' in saved.description
    if 'reason' in payload:
        assert '质量问题' in saved.description
    current = await conversation_repository.get_conversation(conversation.id)
    assert current.status == '进行中'


@pytest.mark.anyio
@pytest.mark.parametrize('changes,status', [
    ({'user_id':'another-user'}, 403),
    ({'ticket_type':'未知'}, 422),
    ({'description':'   '}, 422),
    ({'ticket_type':'退款'}, 400),
    ({'ticket_type':'退款', 'order_id':'1001'}, 400),
    ({'ticket_type':'退款', 'reason':'质量问题'}, 400),
    ({'order_id':'missing'}, 400),
    ({'reason':'未知原因'}, 422),
    ({'conversation_id':999999999999}, 404),
])
async def test_invalid_submission_does_not_write_ticket(ticket_client, changes, status):
    client, conversation = ticket_client
    payload = {'user_id':conversation.user_id, 'conversation_id':conversation.id,
               'ticket_type':'投诉', 'description':'需要跟进'}
    response = await client.post('/api/tickets', json={**payload, **changes})
    assert response.status_code == status
    async with get_session() as session:
        assert not (await session.scalars(select(Ticket).where(Ticket.conversation_id == conversation.id))).all()
