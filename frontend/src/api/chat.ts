import type { ChatRequest, ChatStreamEvent, CreateTicketRequest, ResumeRequest, TicketResult } from '../types/chat'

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

export function streamChat(request: ChatRequest, onEvent: (event: ChatStreamEvent) => void): Promise<void> {
  return readChatStream('/api/chat', request, onEvent)
}

export function streamResume(request: ResumeRequest, onEvent: (event: ChatStreamEvent) => void): Promise<void> {
  return readChatStream('/api/chat/resume', request, onEvent)
}

export async function createTicket(request: CreateTicketRequest): Promise<TicketResult> {
  const response = await fetch('/api/tickets', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request),
  })
  if (!response.ok) {
    const data = await response.json().catch(() => ({})) as { detail?: unknown }
    throw new Error(typeof data.detail === 'string' ? data.detail : '工单创建失败，请检查表单内容后重试。')
  }
  return response.json() as Promise<TicketResult>
}

async function readChatStream(
  path: string,
  request: ChatRequest | ResumeRequest,
  onEvent: (event: ChatStreamEvent) => void,
): Promise<void> {
  const response = await fetch(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request),
  })
  if (!response.ok) {
    const data = await response.json().catch(() => ({})) as { message?: string; detail?: string }
    throw new Error(data.message || data.detail || '请求失败，请稍后重试。')
  }
  if (!response.body) throw new Error('请求失败，请稍后重试。')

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
      if (!data) continue

      if (event === 'error') {
        const error = JSON.parse(data) as { message?: string }
        throw new Error(error.message || '模型调用失败，请稍后重试。')
      }
      const chunk = JSON.parse(data) as ChatStreamEvent
      onEvent(chunk)
      if (chunk.event === 'done' || chunk.event === 'interrupt') {
        await reader.cancel()
        return
      }
    }

    if (done) return
  }
}
