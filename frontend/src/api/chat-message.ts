import type { ChatMessage, ChatStreamEvent } from '../types/chat'

export function applyChatEvent(message: ChatMessage, event: ChatStreamEvent): ChatMessage {
  if (event.event === 'tool') {
    return { ...message, tools: [...(message.tools ?? []), { name: event.name, label: event.label }] }
  }
  if (event.event === 'citations') return { ...message, citations: event.items }
  if (event.event === 'actions') return { ...message, actions: event.items }
  if (event.event === 'done') return { ...message, isComplete: true }
  if (event.event === 'delta') return { ...message, content: message.content + event.text }
  return message
}
