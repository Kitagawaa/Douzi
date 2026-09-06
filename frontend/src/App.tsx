import { type FormEvent, useEffect, useRef, useState } from 'react'

import { streamChat } from './api/chat'
import type { ChatMessage } from './types/chat'


const SESSION_KEY = 'douzi-session-id'

function getSessionId(): string {
  const savedSessionId = sessionStorage.getItem(SESSION_KEY)
  if (savedSessionId) return savedSessionId

  const sessionId = crypto.randomUUID()
  sessionStorage.setItem(SESSION_KEY, sessionId)
  return sessionId
}

function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: 'welcome',
      role: 'assistant',
      content: '你好，我是豆子客服。请问有什么可以帮助你？',
    },
  ])
  const [input, setInput] = useState('')
  const [isSending, setIsSending] = useState(false)
  const messageListRef = useRef<HTMLDivElement>(null)
  const sessionId = useRef(getSessionId())

  useEffect(() => {
    const messageList = messageListRef.current
    if (messageList) messageList.scrollTop = messageList.scrollHeight
  }, [messages])

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const message = input.trim()
    if (!message || isSending) return

    const assistantMessageId = crypto.randomUUID()
    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: 'user', content: message },
      { id: assistantMessageId, role: 'assistant', content: '' },
    ])
    setInput('')
    setIsSending(true)

    try {
      await streamChat(
        { session_id: sessionId.current, message },
        (delta) => {
          setMessages((current) =>
            current.map((item) =>
              item.id === assistantMessageId
                ? { ...item, content: item.content + delta }
                : item,
            ),
          )
        },
      )
    } catch (error) {
      const errorMessage =
        error instanceof Error ? error.message : '请求失败，请稍后重试。'
      setMessages((current) =>
        current.map((item) =>
          item.id === assistantMessageId
            ? { ...item, content: errorMessage, isError: true }
            : item,
        ),
      )
    } finally {
      setIsSending(false)
    }
  }

  return (
    <main className="chat-page">
      <section className="chat-panel">
        <header className="chat-header">
          <div className="brand">豆</div>
          <div>
            <h1>豆子客服</h1>
            <p><span />在线为你服务</p>
          </div>
        </header>

        <div className="message-list" ref={messageListRef} aria-live="polite">
          {messages.map((message) => (
            <article
              className={`message message--${message.role}${message.isError ? ' message--error' : ''}`}
              key={message.id}
            >
              {message.role === 'assistant' && <div className="avatar">豆</div>}
              <p>{message.content || '正在思考…'}</p>
            </article>
          ))}
        </div>

        <form className="chat-form" onSubmit={handleSubmit}>
          <label className="sr-only" htmlFor="message">输入消息</label>
          <textarea
            id="message"
            rows={1}
            value={input}
            placeholder="请输入你的问题……"
            disabled={isSending}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                event.currentTarget.form?.requestSubmit()
              }
            }}
          />
          <button type="submit" disabled={isSending || !input.trim()}>
            {isSending ? '回复中' : '发送'}
          </button>
        </form>
      </section>
    </main>
  )
}

export default App
