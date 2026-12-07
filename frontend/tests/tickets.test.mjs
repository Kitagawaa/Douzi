import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createTicket } from '../src/api/chat.ts'

test('submits the completed ticket form and returns its number', async (t) => {
  const request = { user_id:'demo-user', conversation_id:1, ticket_type:'退款',
    description:'饮水机不出水', order_id:'1001', reason:'质量问题' }
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/tickets')
    assert.equal(options.method, 'POST')
    assert.deepEqual(JSON.parse(options.body), request)
    return Response.json({ ticket_no:'T123', status:'待处理' })
  })
  assert.deepEqual(await createTicket(request), { ticket_no:'T123', status:'待处理' })
})

test('preserves a ticket submission error without retrying', async (t) => {
  let calls = 0
  t.mock.method(globalThis, 'fetch', async () => {
    calls++
    return Response.json({ detail:'无法访问该会话。' }, { status:403 })
  })
  await assert.rejects(createTicket({ user_id:'demo-user', conversation_id:1,
    ticket_type:'投诉', description:'需要跟进' }), /无法访问/)
  assert.equal(calls, 1)
})

test('reports a readable error when ticket service returns non-JSON', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => new Response('gateway failed', { status:502 }))
  await assert.rejects(createTicket({ user_id:'demo-user', conversation_id:1,
    ticket_type:'咨询', description:'需要跟进' }), /工单创建失败/)
})
