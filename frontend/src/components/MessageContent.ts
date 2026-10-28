import { createElement, useMemo } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'

import type { Citation } from '../types/chat'
import { remarkCitations } from './citations.ts'

export function MessageContent({ content, citations = [], onCitation }: {
  content: string
  citations?: Citation[]
  onCitation?: (citation: Citation) => void
}) {
  const byNumber = useMemo(() => new Map(citations.map((citation) => [citation.n, citation])), [citations])
  // 保持链接组件身份稳定，避免打开弹窗时重建角标、丢失返回焦点。
  const components = useMemo<Components>(() => ({
    a: ({ node, children, ...props }) => {
      // 只认插件生成的标记，普通 Markdown 链接不变。
      const citation = byNumber.get(Number(node?.properties['data-citation']))
      if (!citation || !onCitation) return createElement('a', props, children)
      return createElement('sup', null, createElement('button', {
        type: 'button', className: 'citation-marker',
        'aria-label': `查看引用 [${citation.n}]`, title: citation.section_path || '查看来源',
        onClick: () => onCitation(citation),
      }, children))
    },
  }), [byNumber, onCitation])
  return createElement(ReactMarkdown, {
    skipHtml: true,
    remarkPlugins: [[remarkCitations, new Set(byNumber.keys())]],
    components,
  }, content)
}
