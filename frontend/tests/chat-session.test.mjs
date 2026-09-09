import assert from 'node:assert/strict'
import { test } from 'node:test'

import {
  getConversationId,
  getOrCreateUserId,
  saveConversationId,
} from '../src/api/chat-session.ts'


function memoryStorage() {
  const values = new Map()
  return {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
  }
}


test('keeps one browser user id in local storage', () => {
  const storage = memoryStorage()

  assert.equal(getOrCreateUserId(storage, () => 'user-1'), 'user-1')
  assert.equal(getOrCreateUserId(storage, () => 'user-2'), 'user-1')
})


test('reads and replaces the current conversation id', () => {
  const storage = memoryStorage()

  assert.equal(getConversationId(storage), null)
  saveConversationId(storage, 1001)
  assert.equal(getConversationId(storage), 1001)
  saveConversationId(storage, 1002)
  assert.equal(getConversationId(storage), 1002)
})
