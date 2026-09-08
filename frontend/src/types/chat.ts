export type ChatRole = 'user' | 'assistant'

export interface ChatTool {
  name: string
  label: string
}

export type ChatStreamEvent =
  | ({ event: 'tool' } & ChatTool)
  | { event: 'delta'; text: string }
  | { event: 'done' }

export interface ChatMessage {
  id: string
  role: ChatRole
  content: string
  isError?: boolean
  tools?: ChatTool[]
}

export interface ChatRequest {
  session_id: string
  message: string
}
