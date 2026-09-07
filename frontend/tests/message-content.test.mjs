import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { MessageContent } from '../src/components/MessageContent.ts'

test('renders emphasis and lists in assistant messages', () => {
  const html = renderToStaticMarkup(createElement(MessageContent, {
    content: '**订单号**：123456\n\n- 运输中\n- 上海转运中心',
  }))
  assert.match(html, /<strong>订单号<\/strong>/)
  assert.match(html, /<ul>/)
  assert.match(html, /<li>运输中<\/li>/)
})

test('does not render raw HTML or executable links', () => {
  const html = renderToStaticMarkup(createElement(MessageContent, {
    content: '<script>alert(1)</script>\n\n[链接](javascript:alert%281%29)',
  }))
  assert.doesNotMatch(html, /<script|javascript:/)
})
