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

const sources = [1, 2].map((n) => ({
  n, chunk_id: n, source_file: '来源.md', section_path: `章节${n}`, question: '问题', answer: '原文',
}))

test('makes only known complete citations interactive, including adjacent and repeated ones', () => {
  const html = renderToStaticMarkup(createElement(MessageContent, {
    content: '正文[1][2]，再次[1]，无效[99]，未完成[1', citations: sources, onCitation: () => {},
  }))
  assert.equal((html.match(/class="citation-marker"/g) ?? []).length, 3)
  assert.match(html, /无效\[99\]，未完成\[1/)
})

test('keeps code, existing links and images out of citation decoration', () => {
  const html = renderToStaticMarkup(createElement(MessageContent, {
    content: '`示例[1]`\n\n```text\n代码[1]\n```\n\n[链接[1]](https://example.com)\n\n![图片[1]](https://example.com/a.png)',
    citations: sources, onCitation: () => {},
  }))
  assert.doesNotMatch(html, /citation-marker/)
  assert.match(html, /<code>示例\[1\]<\/code>/)
  assert.match(html, /href="https:\/\/example.com"/)
})
