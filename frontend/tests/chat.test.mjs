import assert from 'node:assert/strict'
import { test } from 'node:test'
import { streamChat } from '../src/api/chat.ts'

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
