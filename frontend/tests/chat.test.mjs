import assert from 'node:assert/strict'
import { test } from 'node:test'
import { streamChat, streamResume } from '../src/api/chat.ts'

function mockStream(t, text, expectedRequest) {
  const bytes = new TextEncoder().encode(text)
  t.mock.method(globalThis, 'fetch', async (_url, options) => {
    assert.deepEqual(JSON.parse(options.body), expectedRequest)
    return new Response(new ReadableStream({
      start(controller) {
        // Split inside UTF-8 characters and SSE delimiters.
        for (const byte of bytes) controller.enqueue(Uint8Array.of(byte))
        controller.close()
      },
    }))
  })
}

test('dispatches tool and text separately across fragmented SSE frames', async (t) => {
  const request = { user_id: 'user-1', conversation_id: null, message: '查询物流' }
  mockStream(t, 'data: {"event":"conversation","conversation_id":1001}\r\n\r\n'
    + 'data: {"event":"tool","name":"query_logistics","label":"查询物流"}\r\n\r\n'
    + 'data: {"event":"delta","text":"订单 1001"}\r\n\r\n'
    + 'data: {"event":"delta","text":"运输中"}\r\n\r\n'
    + 'data: {"event":"done"}\r\n\r\n'
    + 'data: {"event":"delta","text":"不应读取"}\r\n\r\n', request)
  const events = []
  await streamChat(request, (event) => events.push(event))
  assert.deepEqual(events, [
    { event: 'conversation', conversation_id: 1001 },
    { event: 'tool', name: 'query_logistics', label: '查询物流' },
    { event: 'delta', text: '订单 1001' },
    { event: 'delta', text: '运输中' },
    { event: 'done' },
  ])
})

test('ordinary replies have no tool event', async (t) => {
  const request = { user_id: 'user-1', conversation_id: 1001, message: '你好' }
  mockStream(t, 'data: {"event":"conversation","conversation_id":1001}\n\n'
    + 'data: {"event":"delta","text":"你好"}\n\ndata: {"event":"done"}\n\n', request)
  const events = []
  await streamChat(request, (event) => events.push(event))
  assert.deepEqual(events, [
    { event: 'conversation', conversation_id: 1001 },
    { event: 'delta', text: '你好' },
    { event: 'done' },
  ])
})

test('surfaces server errors', async (t) => {
  const request = { user_id: 'user-1', conversation_id: 1001, message: '你好' }
  mockStream(t, 'event: error\ndata: {"message":"模型调用失败，请稍后重试。"}\n\n', request)
  await assert.rejects(streamChat(request, () => {}), /模型调用失败/)
})

const pending = { event: 'interrupt', interrupt_id: 'pick-1', type: 'select_order', orders: [], expires_at: '2026-11-05T00:00:00Z' }
test('interrupt ends the stream before later text', async (t) => {
  const request = { user_id: 'u', conversation_id: 1, message: '退款' }
  mockStream(t, `data: ${JSON.stringify(pending)}\n\ndata: {"event":"delta","text":"不应读取"}\n\n`, request)
  const events = []
  await streamChat(request, (event) => events.push(event))
  assert.deepEqual(events, [pending])
})
test('resume posts the selected order and reads acceptance before reply', async (t) => {
  const request = { user_id: 'u', conversation_id: 1, interrupt_id: 'pick-1', order_id: 'MO1' }
  const order = { order_id: 'MO1', product_name: '豆子', amount: 10, status: '已签收', signed_at: '2026-11-01', is_mock: true }
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/chat/resume')
    assert.deepEqual(JSON.parse(options.body), request)
    return new Response(`data: ${JSON.stringify({ event: 'order_selected', order })}\n\ndata: {"event":"done"}\n\n`)
  })
  const events = []
  await streamResume(request, (event) => events.push(event))
  assert.deepEqual(events, [{ event: 'order_selected', order }, { event: 'done' }])
})

test('interrupt cancels a stream even when the server has not closed it', async (t) => {
  let cancelled = false
  t.mock.method(globalThis, 'fetch', async () => new Response(new ReadableStream({
    start(controller) { controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(pending)}\n\n`)) },
    cancel() { cancelled = true },
  })))
  const events = []
  await streamChat({ user_id: 'u', conversation_id: 1, message: '退款' }, (event) => events.push(event))
  assert.deepEqual(events, [pending])
  assert.equal(cancelled, true)
})

test('resume surfaces an expired selection without creating acceptance', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '选单已过期' }, { status: 409 }))
  const events = []
  await assert.rejects(streamResume({ user_id: 'u', conversation_id: 1, interrupt_id: 'pick-1', order_id: 'MO1' },
    (event) => events.push(event)), /选单已过期/)
  assert.deepEqual(events, [])
})

test('rejects EOF after ticket acceptance without a final result', async (t) => {
  const request = { user_id: 'u', conversation_id: 1, interrupt_id: 'ticket-1', confirmed: true }
  mockStream(t, 'data: {"event":"ticket_decided","confirmed":true}\n\n', request)
  const events = []
  await assert.rejects(streamResume(request, (event) => events.push(event)), /结果尚未确认/)
  assert.deepEqual(events, [{ event: 'ticket_decided', confirmed: true }])
})

test('rejects EOF after partial reply instead of marking it complete', async (t) => {
  const request = { user_id: 'u', conversation_id: 1, message: '查询订单' }
  mockStream(t, 'data: {"event":"delta","text":"订单"}\n\n', request)
  const events = []
  await assert.rejects(streamChat(request, (event) => events.push(event)), /结果尚未确认/)
  assert.deepEqual(events, [{ event: 'delta', text: '订单' }])
})
