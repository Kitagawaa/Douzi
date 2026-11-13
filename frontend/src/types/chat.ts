export type ChatRole = 'user' | 'assistant'

export interface ConversationPreview {
  id: number
  preview: string | null
}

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
  draft?: TicketDraft
}

export type TicketType = '退款' | '售后' | '投诉' | '咨询'

export interface TicketDraft {
  ticket_type?: TicketType
  order_id?: string
  description?: string
}

export interface CreateTicketRequest {
  user_id: string
  conversation_id: number
  ticket_type: TicketType
  description: string
  order_id?: string
  reason?: string
}

export interface TicketResult {
  ticket_no: string
  status: string
}

export interface MockOrder {
  order_id: string
  product_name: string
  amount: number
  status: string
  signed_at: string
  is_mock: true
}

export interface OrderInterrupt {
  event: 'interrupt'
  interrupt_id: string
  type: 'select_order'
  orders: MockOrder[]
  expires_at: string
}

export interface OrderSelection {
  status: 'pending' | 'selected'
  order?: MockOrder
}

export interface TicketInterrupt {
  event: 'interrupt'
  interrupt_id: string
  type: 'confirm_ticket'
  tool_call_id: string
  ticket: { ticket_type: TicketType; description: string }
  expires_at: string
}

export interface TicketPreviewState {
  status: 'pending' | 'confirmed' | 'cancelled'
  ticket: TicketInterrupt['ticket']
}

export type ResumeRequest = {
  user_id: string
  conversation_id: number
  interrupt_id: string
} & ({ order_id: string } | { confirmed: boolean })

export type ChatStreamEvent =
  | OrderInterrupt
  | TicketInterrupt
  | { event: 'ticket_decided'; confirmed: boolean }
  | { event: 'order_selected'; order: MockOrder }
  | { event: 'conversation'; conversation_id: number }
  | ({ event: 'tool' } & ChatTool)
  | { event: 'citations'; items: Citation[] }
  | { event: 'delta'; text: string }
  | { event: 'actions'; items: ChatAction[] }
  | { event: 'done'; message_id?: number }

export interface ChatMessage {
  id: string
  savedMessageId?: number
  conversationId?: number
  role: ChatRole
  content: string
  orderSelection?: OrderSelection
  ticketPreview?: TicketPreviewState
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
