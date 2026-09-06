import type { ChatRequest } from '../types/chat'

interface ChatChunk {
  delta?: string
  message?: string
}

function readFrame(frame: string): { event: string; data: string } {
  let event = 'message'
  const dataLines: string[] = []

  for (const line of frame.split('\n')) {
    if (line.startsWith('event:')) {
      event = line.slice(6).trim()
    }
    if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trimStart())
    }
  }

  return { event, data: dataLines.join('\n') }
}

export async function streamChat(
  request: ChatRequest,
  onDelta: (text: string) => void,
): Promise<void> {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
  })

  if (!response.ok || !response.body) {
    throw new Error('请求失败，请稍后重试。')
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { value, done } = await reader.read()
    buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done })
    buffer = buffer.replaceAll('\r\n', '\n')

    const frames = buffer.split('\n\n')
    buffer = frames.pop() ?? ''

    for (const frame of frames) {
      if (!frame.trim()) continue

      const { event, data } = readFrame(frame)
      if (data === '[DONE]') return
      if (!data) continue

      const chunk = JSON.parse(data) as ChatChunk
      if (event === 'error') {
        throw new Error(chunk.message || '模型调用失败，请稍后重试。')
      }
      if (chunk.delta) onDelta(chunk.delta)
    }

    if (done) return
  }
}
