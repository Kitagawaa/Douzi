export type ChatRole = 'user' | 'assistant'

export interface ChatTool {
  name: string
  label: string
}

export interface Citation {
  n: number
  chunk_id: number
  source_file: string | null
  section_path: string
  question: string
  answer: string
}

export interface ChatAction {
  type: 'transfer_human' | 'create_ticket'
}

export type ChatStreamEvent =
  | { event: 'conversation'; conversation_id: number }
  | ({ event: 'tool' } & ChatTool)
  | { event: 'citations'; items: Citation[] }
  | { event: 'delta'; text: string }
  | { event: 'actions'; items: ChatAction[] }
  | { event: 'done' }

export interface ChatMessage {
  id: string
  role: ChatRole
  content: string
  isError?: boolean
  isComplete?: boolean
  feedback?: 'up' | 'down'
  tools?: ChatTool[]
  citations?: Citation[]
  actions?: ChatAction[]
  completedActions?: ChatAction['type'][]
}

export interface ChatRequest {
  user_id: string
  conversation_id: number | null
  message: string
}
