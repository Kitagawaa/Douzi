import type { ChatMessage, ChatStreamEvent } from '../types/chat'

export function applyChatEvent(message: ChatMessage, event: ChatStreamEvent): ChatMessage {
  if (event.event === 'conversation') return { ...message, conversationId: event.conversation_id }
  if (event.event === 'interrupt' && event.type === 'confirm_ticket') return {
    ...message, content: message.content || '请核对工单信息后提交。',
    ticketPreview: { status: 'pending', ticket: event.ticket },
  }
  if (event.event === 'interrupt') return {
    ...message, content: message.content || '请选择需要处理的模拟订单。',
    orderSelection: { status: 'pending' },
  }
  if (event.event === 'ticket_decided' && message.ticketPreview) return {
    ...message, ticketPreview: { ...message.ticketPreview, status: event.confirmed ? 'confirmed' : 'cancelled' },
  }
  if (event.event === 'order_selected' && message.orderSelection) return {
    ...message, orderSelection: { ...message.orderSelection, status: 'selected', order: event.order },
  }
  if (event.event === 'tool') {
    return { ...message, tools: [...(message.tools ?? []), { name: event.name, label: event.label }] }
  }
  if (event.event === 'citations') return { ...message, citations: event.items }
  if (event.event === 'actions') return { ...message, actions: event.items }
  if (event.event === 'done') return { ...message, isComplete: true, savedMessageId: event.message_id }
  if (event.event === 'delta') return { ...message, content: message.content + event.text }
  return message
}
