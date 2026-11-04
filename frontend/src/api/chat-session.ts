const CONVERSATION_ID_KEY = 'douzi-conversation-id'

interface ChatStorage {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
  removeItem(key: string): void
}

export function getConversationId(storage: ChatStorage): number | null {
  const saved = storage.getItem(CONVERSATION_ID_KEY)
  if (!saved) return null

  const conversationId = Number(saved)
  return Number.isSafeInteger(conversationId) && conversationId > 0
    ? conversationId
    : null
}

export function saveConversationId(
  storage: ChatStorage,
  conversationId: number,
): void {
  storage.setItem(CONVERSATION_ID_KEY, String(conversationId))
}

export function clearConversationId(storage: ChatStorage): void {
  storage.removeItem(CONVERSATION_ID_KEY)
}
