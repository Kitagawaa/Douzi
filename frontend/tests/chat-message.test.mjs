import assert from 'node:assert/strict'
import { test } from 'node:test'
import { applyChatEvent } from '../src/api/chat-message.ts'

test('retains every tool badge separately from streamed text', () => {
  let message = { id: 'a', role: 'assistant', content: '' }
  for (const event of [
    { event: 'tool', name: 'query_order', label: '查询订单' },
    { event: 'tool', name: 'query_logistics', label: '查询物流' },
    { event: 'delta', text: '订单' },
    { event: 'delta', text: '已发货' },
  ]) message = applyChatEvent(message, event)
  assert.deepEqual(message.tools, [
    { name: 'query_order', label: '查询订单' },
    { name: 'query_logistics', label: '查询物流' },
  ])
  assert.equal(message.content, '订单已发货')
  assert.equal(applyChatEvent({ id: 'b', role: 'assistant', content: '' }, { event: 'delta', text: '你好' }).tools, undefined)
})
