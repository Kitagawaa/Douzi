export type ChatRole = 'user' | 'assistant'

export interface ChatTool {
  name: string
  label: string
}

export type ChatStreamEvent =
  | { event: 'conversation'; conversation_id: number }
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
  user_id: string
  conversation_id: number | null
  message: string
}
