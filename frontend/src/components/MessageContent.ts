import { createElement } from 'react'
import ReactMarkdown from 'react-markdown'

export function MessageContent({ content }: { content: string }) {
  return createElement(ReactMarkdown, { skipHtml: true }, content)
}
