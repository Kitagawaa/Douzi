import type { Root } from 'mdast'

interface MarkdownNode {
  type: string
  value?: string
  url?: string
  children?: MarkdownNode[]
  data?: unknown
}

// 只转换普通文本中的有效编号，不进入代码、链接或图片。
export function remarkCitations(numbers: Set<number>) {
  return (tree: Root) => {
    function walk(node: MarkdownNode) {
      if (['code', 'inlineCode', 'link', 'linkReference', 'image', 'imageReference', 'html'].includes(node.type)) return
      if (!node.children) return
      node.children = node.children.flatMap((child): MarkdownNode[] => {
        if (child.type !== 'text') {
          walk(child)
          return [child]
        }
        const value = child.value ?? ''
        const parts: MarkdownNode[] = []
        let offset = 0
        for (const match of value.matchAll(/\[([1-9]\d*)\]/g)) {
          const n = Number(match[1])
          if (!numbers.has(n)) continue
          if (match.index > offset) parts.push({ type: 'text', value: value.slice(offset, match.index) })
          parts.push({
            type: 'link', url: `#citation-${n}`, children: [{ type: 'text', value: match[0] }],
            data: { hProperties: { 'data-citation': n } },
          })
          offset = match.index + match[0].length
        }
        if (!offset) return [child]
        if (offset < value.length) parts.push({ type: 'text', value: value.slice(offset) })
        return parts
      })
    }
    walk(tree)
  }
}
