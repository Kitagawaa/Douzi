import { type FormEvent, useEffect, useRef, useState } from 'react'

import { streamChat } from './api/chat'
import { applyChatEvent } from './api/chat-message'
import {
  clearConversationId,
  getConversationId,
  getOrCreateUserId,
  saveConversationId,
} from './api/chat-session'
import { MessageContent } from './components/MessageContent'
import { CitationDialog } from './components/CitationDialog'
import { AnswerFeedback } from './components/AnswerFeedback'
import { KnowledgeBasePage } from './components/KnowledgeBasePage'
import { KnowledgeMiningPage } from './components/KnowledgeMiningPage'
import { KnowledgeSearchPage } from './components/KnowledgeSearchPage'
import { VectorStorePage } from './components/VectorStorePage'
import { PageNavigation, type Page } from './components/PageNavigation'
import type { ChatAction, ChatMessage, Citation } from './types/chat'


function ServiceIcon() {
  return <svg viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <path d="M7 17v-3a9 9 0 0 1 18 0v3M7 16H5v7h5v-7H7Zm18 0h2v7h-5v-7h3Zm0 7c0 4-4 5-8 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    <path d="M15 27h3" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
  </svg>
}

const WELCOME_MESSAGE: ChatMessage = {
  id: 'welcome',
  role: 'assistant',
  content: '你好，这里是豆子客服，请问有什么可以帮您？',
}

function pageFromPath(path: string): Page {
  if (path === '/kb/mining') return 'knowledge-mining'
  if (path === '/kb/vectors') return 'vector-store'
  if (path === '/kb/search') return 'knowledge-search'
  if (path === '/kb') return 'knowledge'
  return 'chat'
}

function App() {
  const [page, setPage] = useState<Page>(() => pageFromPath(window.location.pathname))
  const [messages, setMessages] = useState<ChatMessage[]>([WELCOME_MESSAGE])
  const [input, setInput] = useState('')
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null)
  const [isSending, setIsSending] = useState(false)
  const messageListRef = useRef<HTMLDivElement>(null)
  const userId = useRef(getOrCreateUserId(localStorage, () => crypto.randomUUID()))
  const conversationId = useRef(getConversationId(localStorage))

  useEffect(() => {
    const handlePopState = () => setPage(pageFromPath(window.location.pathname))
    window.addEventListener('popstate', handlePopState)
    return () => window.removeEventListener('popstate', handlePopState)
  }, [])

  useEffect(() => {
    const messageList = messageListRef.current
    if (messageList) messageList.scrollTop = messageList.scrollHeight
  }, [messages, page])

  function handleNavigate(nextPage: Page) {
    if (nextPage === page) return
    const path = nextPage === 'knowledge' ? '/kb' : nextPage === 'knowledge-mining' ? '/kb/mining' : nextPage === 'vector-store' ? '/kb/vectors' : nextPage === 'knowledge-search' ? '/kb/search' : '/'
    setSelectedCitation(null)
    window.history.pushState(null, '', path)
    setPage(nextPage)
  }

  function handleNewConversation() {
    if (isSending) return
    setSelectedCitation(null)
    clearConversationId(localStorage)
    conversationId.current = null
    setMessages([WELCOME_MESSAGE])
    setInput('')
  }

  function handleFeedback(messageId: string, feedback: 'up' | 'down') {
    // 一条完成的回答只接受一次反馈，刷新后不保留。
    setMessages((current) => current.map((message) =>
      message.id === messageId && message.role === 'assistant' && message.isComplete && !message.isError && !message.feedback
        ? { ...message, feedback }
        : message,
    ))
  }

  function handleAction(messageId: string, actionType: ChatAction['type']) {
    // 两个操作仅在页面内模拟，各自记录已点击状态，不请求后端。
    const texts = actionType === 'transfer_human'
      ? ['已转接人工客服', '您好，我是客服小猫，请问有什么可以帮您的？']
      : ['工单已创建（模拟）']
    const replies: ChatMessage[] = texts.map((content) => ({
      id: crypto.randomUUID(), role: 'assistant', content,
    }))
    setMessages((current) => {
      const target = current.find((message) => message.id === messageId)
      if (!target?.isComplete || target.isError || target.completedActions?.includes(actionType)) return current
      return [
        ...current.map((message) => message.id === messageId
          ? { ...message, completedActions: [...(message.completedActions ?? []), actionType] }
          : message),
        ...replies,
      ]
    })
  }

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
      <div className={`page-workspace${page !== 'chat' ? ' page-workspace--knowledge' : ''}`}>
      <PageNavigation page={page} onNavigate={handleNavigate} />
      {page === 'knowledge' ? <KnowledgeBasePage /> : page === 'knowledge-mining' ? <KnowledgeMiningPage /> : page === 'vector-store' ? <VectorStorePage /> : page === 'knowledge-search' ? <KnowledgeSearchPage /> : <section className="chat-panel">
        <header className="chat-header">
          <div className="service-mark"><ServiceIcon /></div>
          <div>
            <h1>豆子客服</h1>
          </div>
          <button className="new-conversation" type="button" onClick={handleNewConversation} disabled={isSending}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M12 5v14M5 12h14" /></svg>
            新对话
          </button>
        </header>

        <div className="message-list" ref={messageListRef} aria-live="polite">
          {messages.map((message) => (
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
                    ? <MessageContent content={message.content} citations={message.citations} onCitation={setSelectedCitation} />
                    : <p className="user-text">{message.content}</p>
                ) : <p className="thinking">正在输入…</p>}
                {message.role === 'assistant' && message.isComplete && !message.isError && !!message.actions?.length &&
                  <div className="chat-actions">
                    {message.actions.map((action) => (
                      <button
                        key={action.type}
                        type="button"
                        disabled={message.completedActions?.includes(action.type)}
                        onClick={() => handleAction(message.id, action.type)}
                      >
                        {action.type === 'transfer_human' ? '转人工' : '建工单'}
                      </button>
                    ))}
                  </div>}
                {message.role === 'assistant' && message.isComplete && !message.isError && message.content.trim() &&
                  <AnswerFeedback value={message.feedback} onSelect={(value) => handleFeedback(message.id, value)} />}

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
      </section>}
      </div>
      {selectedCitation && <CitationDialog citation={selectedCitation} onClose={() => setSelectedCitation(null)} />}
    </main>
  )
}

export default App
