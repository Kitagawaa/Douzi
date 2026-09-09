import { type FormEvent, useEffect, useRef, useState } from 'react'

import { streamChat } from './api/chat'
import { applyChatEvent } from './api/chat-message'
import {
  getConversationId,
  getOrCreateUserId,
  saveConversationId,
} from './api/chat-session'
import { MessageContent } from './components/MessageContent'
import type { ChatMessage } from './types/chat'


function ServiceIcon() {
  return <svg viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <path d="M7 17v-3a9 9 0 0 1 18 0v3M7 16H5v7h5v-7H7Zm18 0h2v7h-5v-7h3Zm0 7c0 4-4 5-8 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    <path d="M15 27h3" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
  </svg>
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
  const userId = useRef(getOrCreateUserId(localStorage, () => crypto.randomUUID()))
  const conversationId = useRef(getConversationId(localStorage))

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
        {
          user_id: userId.current,
          conversation_id: conversationId.current,
          message,
        },
        (event) => {
          if (event.event === 'conversation') {
            conversationId.current = event.conversation_id
            saveConversationId(localStorage, event.conversation_id)
            return
          }
          if (event.event === 'done') {
            setIsSending(false)
            return
          }
          setMessages((current) =>
            current.map((item) => {
              if (item.id !== assistantMessageId) return item
              return applyChatEvent(item, event)
            }),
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
          <div className="service-mark"><ServiceIcon /></div>
          <div>
            <h1>豆子客服</h1>
            <p>订单与售后咨询</p>
          </div>
          <span className="service-status"><i />在线服务</span>
        </header>

        <div className={`message-list${messages.length === 1 ? ' message-list--welcome' : ''}`} ref={messageListRef} aria-live="polite">
          {messages.length === 1 && <div className="welcome">
            <div className="welcome-mark"><ServiceIcon /></div>
            <span className="welcome-eyebrow">豆子 · 随时为你</span>
            <h2>有什么可以帮你？</h2>
            <p>关于订单、物流或售后，<br />把你的问题交给我。</p>
          </div>}
          {messages.filter((message) => message.id !== 'welcome').map((message) => (
            <article
              className={`message message--${message.role}${message.isError ? ' message--error' : ''}`}
              key={message.id}
            >
              <div className="message-body">
                {message.role === 'assistant' && message.tools?.map((tool, index) => (
                  <span className="tool-badge" key={`${tool.name}-${index}`}>
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                      <path d="m3 7 9-4 9 4v10l-9 4-9-4V7Z M3 7l9 4 9-4 M12 11v10 M7.5 5l9 4" />
                    </svg>
                    {tool.label}
                  </span>
                ))}
                {message.content ? (
                  message.role === 'assistant'
                    ? <MessageContent content={message.content} />
                    : <p className="user-text">{message.content}</p>
                ) : <p className="thinking">正在思考…</p>}
              </div>
            </article>
          ))}
        </div>

        <div className="composer">
        <form className="chat-form" onSubmit={handleSubmit}>
          <label className="sr-only" htmlFor="message">输入消息</label>
          <textarea
            id="message"
            rows={1}
            value={input}
            placeholder="输入你的问题…"
            disabled={isSending}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault()
                event.currentTarget.form?.requestSubmit()
              }
            }}
          />
          <button type="submit" aria-label={isSending ? '正在回复' : '发送消息'} disabled={isSending || !input.trim()}>
            {isSending ? <span className="sending-indicator">···</span> :
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 19V5m-6 6 6-6 6 6" /></svg>}
          </button>
        </form>
        <p className="composer-hint">Enter 发送 · Shift + Enter 换行</p>
        </div>
      </section>
    </main>
  )
}

export default App
