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

test('keeps citation snapshots on their own reply while text arrives in fragments', () => {
  const firstSource = { n: 1, chunk_id: 12, source_file: '配送.md', section_path: '运费', question: '问', answer: '第一份原文' }
  const secondSource = { ...firstSource, chunk_id: 24, answer: '第二份原文' }
  let first = { id: 'first', role: 'assistant', content: '' }
  for (const event of [
    { event: 'citations', items: [firstSource] },
    { event: 'delta', text: '回答[1' }, { event: 'delta', text: ']' },
  ]) first = applyChatEvent(first, event)
  const second = applyChatEvent({ id: 'second', role: 'assistant', content: '' },
    { event: 'citations', items: [secondSource] })
  assert.equal(first.content, '回答[1]')
  assert.deepEqual(first.citations, [firstSource])
  assert.deepEqual(second.citations, [secondSource])
})

test('marks a reply complete only when done arrives and preserves its sources', () => {
  const source = { n: 1, chunk_id: 12, source_file: '配送.md', section_path: '运费', question: '问', answer: '原文' }
  let message = { id: 'a', role: 'assistant', content: '' }
  message = applyChatEvent(message, { event: 'citations', items: [source] })
  message = applyChatEvent(message, { event: 'delta', text: '回答[1]' })
  assert.equal(message.isComplete, undefined)
  message = applyChatEvent(message, { event: 'done' })
  assert.equal(message.isComplete, true)
  assert.equal(message.content, '回答[1]')
  assert.deepEqual(message.citations, [source])
})

test('keeps action choices on their own completed reply without changing text', () => {
  const items = [{ type: 'transfer_human' }, { type: 'create_ticket',
    draft: { ticket_type:'退款', order_id:'1001', description:'申请退货' } }]
  const first = { id: 'first', role: 'assistant', content: '请选择' }
  let result = applyChatEvent(first, { event: 'actions', items })
  result = applyChatEvent(result, { event: 'done' })
  assert.deepEqual(result.actions, items)
  assert.equal(result.isComplete, true)
  assert.equal(result.content, '请选择')
  assert.equal(first.actions, undefined)
  assert.equal(applyChatEvent({ id: 'next', role: 'assistant', content: '' },
    { event: 'delta', text: '普通回复' }).actions, undefined)
})

test('keeps each reply associated with its original conversation', () => {
  const first = applyChatEvent({ id:'first', role:'assistant', content:'' },
    { event:'conversation', conversation_id:1001 })
  const second = applyChatEvent({ id:'second', role:'assistant', content:'' },
    { event:'conversation', conversation_id:1002 })
  assert.equal(first.conversationId, 1001)
  assert.equal(second.conversationId, 1002)
  assert.equal(applyChatEvent(first, { event:'done' }).conversationId, 1001)
})

test('interruption holds the reply open and acceptance closes its selection card', () => {
  const pending = { event: 'interrupt', interrupt_id: 'pick-1', type: 'select_order', orders: [], expires_at: '2026-11-05T00:00:00Z' }
  const waiting = applyChatEvent({ id: 'a', role: 'assistant', content: '' }, pending)
  assert.equal(waiting.orderSelection.status, 'pending')
  assert.ok(waiting.content.includes('请选择'))
  assert.notEqual(waiting.isComplete, true)
  const order = { order_id: 'MO1', product_name: '豆子', amount: 10, status: '已签收', signed_at: '2026-11-01', is_mock: true }
  const accepted = applyChatEvent(waiting, { event: 'order_selected', order })
  assert.equal(accepted.orderSelection.status, 'selected')
  assert.deepEqual(accepted.orderSelection.order, order)
})
