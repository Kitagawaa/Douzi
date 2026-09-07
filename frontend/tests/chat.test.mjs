import assert from 'node:assert/strict'
import { test } from 'node:test'
import { streamChat } from '../src/api/chat.ts'

function mockStream(t, text) {
  const bytes = new TextEncoder().encode(text)
  t.mock.method(globalThis, 'fetch', async () => new Response(new ReadableStream({
    start(controller) {
      // Split inside UTF-8 characters and SSE delimiters.
      for (const byte of bytes) controller.enqueue(Uint8Array.of(byte))
      controller.close()
    },
  })))
}

test('dispatches tool and text separately across fragmented SSE frames', async (t) => {
  mockStream(t, 'data: {"event":"tool","name":"query_logistics","label":"查询物流"}\r\n\r\n'
    + 'data: {"event":"delta","text":"订单 1001"}\r\n\r\n'
    + 'data: {"event":"delta","text":"运输中"}\r\n\r\n'
    + 'data: {"event":"done"}\r\n\r\n'
    + 'data: {"event":"delta","text":"不应读取"}\r\n\r\n')
  const events = []
  await streamChat({ session_id: 'test', message: '查询物流' }, (event) => events.push(event))
  assert.deepEqual(events, [
    { event: 'tool', name: 'query_logistics', label: '查询物流' },
    { event: 'delta', text: '订单 1001' },
    { event: 'delta', text: '运输中' },
    { event: 'done' },
  ])
})

test('ordinary replies have no tool event', async (t) => {
  mockStream(t, 'data: {"event":"delta","text":"你好"}\n\ndata: {"event":"done"}\n\n')
  const events = []
  await streamChat({ session_id: 'test', message: '你好' }, (event) => events.push(event))
  assert.deepEqual(events, [{ event: 'delta', text: '你好' }, { event: 'done' }])
})

test('surfaces server errors', async (t) => {
  mockStream(t, 'event: error\ndata: {"message":"模型调用失败，请稍后重试。"}\n\n')
  await assert.rejects(streamChat({ session_id: 'test', message: '你好' }, () => {}), /模型调用失败/)
})
