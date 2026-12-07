import { type FormEvent, useEffect, useRef, useState } from 'react'

import { listConversations, readConversation, streamChat, streamResume, submitNegativeFeedback } from './api/chat'
import { applyChatEvent } from './api/chat-message'
import {
  clearConversationId,
  getConversationId,
  saveConversationId,
} from './api/chat-session'
import { MessageContent } from './components/MessageContent'
import { OrderPicker } from './components/OrderPicker'
import { TicketDialog } from './components/TicketDialog'
import { TicketPreview } from './components/TicketPreview'
import { CitationDialog } from './components/CitationDialog'
import { AnswerFeedback } from './components/AnswerFeedback'
import { KnowledgeBasePage } from './components/KnowledgeBasePage'
import { KnowledgeMiningPage } from './components/KnowledgeMiningPage'
import { KnowledgeSearchPage } from './components/KnowledgeSearchPage'
import { KnowledgeReviewPage } from './components/KnowledgeReviewPage'
import { EvalTrendPage } from './components/EvalTrendPage'
import { VectorStorePage } from './components/VectorStorePage'
import { PageNavigation, type Page } from './components/PageNavigation'
import type { ChatAction, ChatMessage, Citation, ConversationPreview, MockOrder, OrderInterrupt, TicketDraft, TicketInterrupt } from './types/chat'


function ServiceIcon() {
  return <svg viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <path d="M7 17v-3a9 9 0 0 1 18 0v3M7 16H5v7h5v-7H7Zm18 0h2v7h-5v-7h3Zm0 7c0 4-4 5-8 5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    <path d="M15 27h3" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
  </svg>
}

// 学习项目统一使用这个用户 ID。
const USER_ID = 'demo-user'

const WELCOME_MESSAGE: ChatMessage = {
  id: 'welcome',
  role: 'assistant',
  content: '你好，这里是豆子客服，请问有什么可以帮您？',
}

function pageFromPath(path: string): Page {
  if (path === '/kb/mining') return 'knowledge-mining'
  if (path === '/kb/vectors') return 'vector-store'
  if (path === '/kb/search') return 'knowledge-search'
  if (path === '/kb/reviews') return 'knowledge-reviews'
  if (path === '/kb/eval-runs') return 'eval-trends'
  if (path === '/kb') return 'knowledge'
  return 'chat'
}

function App() {
  const [page, setPage] = useState<Page>(() => pageFromPath(window.location.pathname))
  const [messages, setMessages] = useState<ChatMessage[]>([WELCOME_MESSAGE])
  const [input, setInput] = useState('')
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null)
  const [isSending, setIsSending] = useState(false)
  const [pendingOrder, setPendingOrder] = useState<{ interrupt: OrderInterrupt; messageId: string } | null>(null)
  const [orderError, setOrderError] = useState('')
  const [pendingTicket, setPendingTicket] = useState<{ interrupt: TicketInterrupt; messageId: string } | null>(null)
  const [ticketError, setTicketError] = useState('')
  const [ticketForm, setTicketForm] = useState<{ messageId: string; conversationId: number; draft: TicketDraft } | null>(null)
  const [conversationId, setConversationId] = useState(() => getConversationId(localStorage))
  const [conversations, setConversations] = useState<ConversationPreview[]>([])
  const [isLoadingHistory, setIsLoadingHistory] = useState(conversationId !== null)
  const [historyError, setHistoryError] = useState('')
  // 防止连续点击重复发送消息或提交选单。
  const requestBusy = useRef(false)
  const messageListRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const handlePopState = () => setPage(pageFromPath(window.location.pathname))
    window.addEventListener('popstate', handlePopState)
    return () => window.removeEventListener('popstate', handlePopState)
  }, [])

  useEffect(() => {
    const messageList = messageListRef.current
    if (messageList) messageList.scrollTop = messageList.scrollHeight
  }, [messages, page])

  useEffect(() => {
    const savedId = getConversationId(localStorage)
    if (savedId === null) return
    const controller = new AbortController()
    requestBusy.current = true
    void readConversation(USER_ID, savedId, controller.signal).then((history) => {
      if (!controller.signal.aborted && history.length) setMessages(history)
    }).catch(() => {
      if (controller.signal.aborted) return
      clearConversationId(localStorage)
      setConversationId(null)
      setHistoryError('历史消息加载失败，请从会话列表重试。')
    }).finally(() => {
      if (controller.signal.aborted) return
      requestBusy.current = false
      setIsLoadingHistory(false)
    })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (page !== 'chat' || isSending) return
    const controller = new AbortController()
    void listConversations(USER_ID, controller.signal).then((items) => {
      if (!controller.signal.aborted) setConversations(items)
    }).catch(() => { /* 列表暂不可用时，聊天仍可继续。 */ })
    return () => controller.abort()
  }, [page, isSending])

  function handleNavigate(nextPage: Page) {
    if (nextPage === page) return
    const path = nextPage === 'knowledge' ? '/kb' : nextPage === 'knowledge-mining' ? '/kb/mining' : nextPage === 'vector-store' ? '/kb/vectors' : nextPage === 'knowledge-search' ? '/kb/search' : nextPage === 'knowledge-reviews' ? '/kb/reviews' : nextPage === 'eval-trends' ? '/kb/eval-runs' : '/'
    setSelectedCitation(null)
    window.history.pushState(null, '', path)
    setPage(nextPage)
  }

  function showConversation(id: number | null, history: ChatMessage[]) {
    setPendingOrder(null)
    setOrderError('')
    setPendingTicket(null)
    setTicketError('')
    setTicketForm(null)
    setSelectedCitation(null)
    setHistoryError('')
    if (id === null) clearConversationId(localStorage)
    else saveConversationId(localStorage, id)
    setConversationId(id)
    setMessages(history.length ? history : [WELCOME_MESSAGE])
    setInput('')
  }

  function handleNewConversation() {
    if (!requestBusy.current) showConversation(null, [])
  }

  async function handleSelectConversation(id: number) {
    if (requestBusy.current || pendingOrder || pendingTicket || id === conversationId) return
    requestBusy.current = true
    setIsLoadingHistory(true)
    setHistoryError('')
    try {
      showConversation(id, await readConversation(USER_ID, id))
    } catch {
      setHistoryError('历史消息加载失败，请重试。')
    } finally {
      requestBusy.current = false
      setIsLoadingHistory(false)
    }
  }

  async function handleFeedback(target: ChatMessage, feedback: 'up' | 'down') {
    if (feedback === 'down' && target.savedMessageId !== undefined) {
      await submitNegativeFeedback(USER_ID, target.savedMessageId)
    }
    setMessages((current) => current.map((message) =>
      message.id === target.id ? { ...message, feedback } : message,
    ))
  }

  function handleAction(messageId: string, action: ChatAction) {
    if (requestBusy.current) return
    const target = messages.find((message) => message.id === messageId)
    if (!target?.isComplete || target.isError || target.completedActions?.includes(action.type)) return
    if (action.type === 'create_ticket') {
      const savedId = target.conversationId ?? conversationId
      if (savedId !== null) setTicketForm({
        messageId, conversationId: savedId, draft: action.draft ?? {},
      })
      return
    }
    // 转人工继续在页面内模拟；建工单由表单提交接口完成。
    const texts = ['已转接人工客服', '您好，我是客服小猫，请问有什么可以帮您的？']
    const replies: ChatMessage[] = texts.map((content) => ({
      id: crypto.randomUUID(), role: 'assistant', content,
    }))
    setMessages((current) => {
      return [
        ...current.map((message) => message.id === messageId
          ? { ...message, completedActions: [...(message.completedActions ?? []), action.type] }
          : message),
        ...replies,
      ]
    })
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const message = input.trim()
    if (!message || requestBusy.current || pendingOrder || pendingTicket) return
    requestBusy.current = true
    setOrderError('')
    setHistoryError('')

    const userMessageId = crypto.randomUUID()
    const assistantMessageId = crypto.randomUUID()
    setMessages((current) => [
      ...current,
      { id: userMessageId, role: 'user', content: message },
      { id: assistantMessageId, role: 'assistant', content: '' },
    ])
    setInput('')
    setIsSending(true)

    try {
      await streamChat(
        {
          user_id: USER_ID,
          conversation_id: conversationId,
          message,
        },
        (event) => {
          if (event.event === 'conversation') {
            // 会话超时后后端会新开一条，界面也只保留新会话的这一轮。
            if (conversationId !== null && conversationId !== event.conversation_id) {
              setMessages((current) => current.filter((item) => item.id === userMessageId || item.id === assistantMessageId))
            }
            setConversationId(event.conversation_id)
            saveConversationId(localStorage, event.conversation_id)
          }
          if (event.event === 'interrupt') {
            if (event.type === 'select_order') {
              setPendingOrder({ interrupt: event, messageId: assistantMessageId })
              setOrderError('')
            } else {
              setPendingTicket({ interrupt: event, messageId: assistantMessageId })
              setTicketError('')
            }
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
      requestBusy.current = false
      setIsSending(false)
    }
  }

  async function handleSelectOrder(order: MockOrder) {
    if (requestBusy.current || !pendingOrder || conversationId === null) return
    requestBusy.current = true
    setIsSending(true)
    setOrderError('')
    const savedId = conversationId
    const selection = pendingOrder
    const assistantMessageId = crypto.randomUUID()
    let accepted = false
    try {
      await streamResume({ user_id: USER_ID, conversation_id: savedId,
        interrupt_id: selection.interrupt.interrupt_id, order_id: order.order_id }, (event) => {
        if (event.event === 'conversation') return
        if (event.event === 'order_selected') {
          if (accepted) return
          accepted = true
          // 后端接受订单后，才记下用户选择并创建下一条回答。
          setMessages((current) => [
            ...current.map((item) => item.id === selection.messageId ? applyChatEvent(item, event) : item),
            { id: crypto.randomUUID(), role: 'user', content: `已选择模拟订单 ${event.order.order_id}（${event.order.product_name}）` },
            { id: assistantMessageId, role: 'assistant', content: '', conversationId: savedId },
          ])
          setPendingOrder(null)
          return
        }
        if (!accepted) return
        setMessages((current) => current.map((item) => item.id === assistantMessageId ? applyChatEvent(item, event) : item))
      })
      if (!accepted) throw new Error('未收到选单确认，请重试。')
    } catch (error) {
      const text = error instanceof Error ? error.message : '选单失败，请稍后重试。'
      if (accepted) setMessages((current) => current.map((item) => item.id === assistantMessageId
        ? { ...item, content: text, isError: true } : item))
      else setOrderError(text)
    } finally {
      requestBusy.current = false
      setIsSending(false)
    }
  }

  async function handleTicketDecision(confirmed: boolean) {
    if (requestBusy.current || !pendingTicket || conversationId === null) return
    requestBusy.current = true
    setIsSending(true)
    setTicketError('')
    const pending = pendingTicket
    const savedId = conversationId
    const replyId = crypto.randomUUID()
    let accepted = false
    try {
      await streamResume({ user_id: USER_ID, conversation_id: savedId,
        interrupt_id: pending.interrupt.interrupt_id, confirmed }, (event) => {
        if (event.event === 'conversation') return
        if (event.event === 'ticket_decided') {
          if (accepted) return
          accepted = true
          setPendingTicket(null)
          setMessages((current) => [
            ...current.map((item) => item.id === pending.messageId ? applyChatEvent(item, event) : item),
            { id: crypto.randomUUID(), role: 'user', content: event.confirmed ? '确认提交工单。' : '取消提交工单。' },
            { id: replyId, role: 'assistant', content: '', conversationId: savedId },
          ])
          return
        }
        if (accepted) setMessages((current) => current.map((item) => item.id === replyId ? applyChatEvent(item, event) : item))
      })
      if (!accepted) throw new Error('未收到确认结果，请重试。')
    } catch (error) {
      const text = error instanceof Error ? error.message : '工单处理失败，请重试。'
      if (accepted) setMessages((current) => current.map((item) => item.id === replyId ? { ...item, content: text, isError: true } : item))
      else setTicketError(text)
    } finally {
      requestBusy.current = false
      setIsSending(false)
    }
  }

  const chatBusy = isSending || isLoadingHistory

  return (
    <main className="chat-page">
      <div className={`page-workspace${page !== 'chat' ? ' page-workspace--knowledge' : ''}`}>
      <PageNavigation page={page} onNavigate={handleNavigate} />
      {page === 'knowledge' ? <KnowledgeBasePage /> : page === 'knowledge-mining' ? <KnowledgeMiningPage /> : page === 'vector-store' ? <VectorStorePage /> : page === 'knowledge-search' ? <KnowledgeSearchPage /> : page === 'knowledge-reviews' ? <KnowledgeReviewPage /> : page === 'eval-trends' ? <EvalTrendPage /> : <div className="chat-workspace">
        <aside className="conversation-sidebar" aria-label="历史会话">
          <h2>历史会话</h2>
          <div className="conversation-list">
            {conversations.length === 0 && <p>暂无会话</p>}
            {conversations.map(({ id, preview }) => (
              <button key={id} type="button" className="conversation-item"
                aria-current={conversationId === id ? 'true' : undefined}
                disabled={chatBusy || !!pendingOrder || !!pendingTicket}
                title={preview || '新对话'}
                onClick={() => void handleSelectConversation(id)}>
                {preview || '新对话'}
              </button>
            ))}
          </div>
        </aside>
        <section className="chat-panel">
        <header className="chat-header">
          <div className="service-mark"><ServiceIcon /></div>
          <div>
            <h1>豆子客服</h1>
          </div>
          <button className="new-conversation" type="button" onClick={handleNewConversation} disabled={chatBusy}>
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M12 5v14M5 12h14" /></svg>
            新对话
          </button>
        </header>

        <div className="message-list" ref={messageListRef} aria-live="polite">
          {isLoadingHistory && <p className="history-notice" role="status">正在加载历史消息…</p>}
          {historyError && <p className="history-notice" role="alert">{historyError}</p>}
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
                {message.orderSelection && <div className="order-selection-card">
                  {message.orderSelection.status === 'pending' ? pendingOrder?.messageId === message.id &&
                    <OrderPicker pending={pendingOrder.interrupt} busy={isSending} error={orderError} onSelect={handleSelectOrder} />
                    : <p>已选择模拟订单 {message.orderSelection.order?.order_id}（{message.orderSelection.order?.product_name}）</p>}
                </div>}
                {message.ticketPreview && <TicketPreview preview={message.ticketPreview} busy={isSending}
                  error={pendingTicket?.messageId === message.id ? ticketError : ''}
                  onDecide={(confirmed) => void handleTicketDecision(confirmed)} />}
                {message.role === 'assistant' && message.isComplete && !message.isError && !!message.actions?.length &&
                  <div className="chat-actions">
                    {message.actions.map((action) => (
                      <button
                        key={action.type}
                        type="button"
                        disabled={chatBusy || message.completedActions?.includes(action.type)}
                        onClick={() => handleAction(message.id, action)}
                      >
                        {action.type === 'transfer_human' ? '转人工' : action.draft?.ticket_type === '退款' ? '申请退货退款' : '建工单'}
                      </button>
                    ))}
                  </div>}
                {message.role === 'assistant' && message.isComplete && !message.isError && message.content.trim() &&
                  <AnswerFeedback value={message.feedback} canDislike={message.savedMessageId !== undefined}
                    onSelect={(value) => handleFeedback(message, value)} />}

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
            placeholder={pendingOrder ? '请先选择订单，或点击“新对话”重新开始' : pendingTicket ? '请先确认或取消工单' : '输入你的问题…'}
            disabled={chatBusy || !!pendingOrder || !!pendingTicket}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault()
                event.currentTarget.form?.requestSubmit()
              }
            }}
          />
          <button type="submit" aria-label={isSending ? '正在回复' : '发送消息'} disabled={chatBusy || !!pendingOrder || !!pendingTicket || !input.trim()}>
            {isSending ? <span className="sending-indicator">···</span> :
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 19V5m-6 6 6-6 6 6" /></svg>}
          </button>
        </form>
        <p className="composer-hint">Enter 发送 · Shift + Enter 换行</p>
        </div>
        </section>
      </div>}
      </div>
      {ticketForm && <TicketDialog draft={ticketForm.draft} userId={USER_ID} conversationId={ticketForm.conversationId}
        onClose={() => setTicketForm(null)} onCreated={(ticket) => {
          setMessages((current) => [
            ...current.map((message) => message.id === ticketForm.messageId
              ? { ...message, completedActions: [...(message.completedActions ?? []), 'create_ticket' as const] }
              : message),
            { id: crypto.randomUUID(), role: 'assistant', content: `工单已创建：${ticket.ticket_no}，状态：${ticket.status}。` },
          ])
          setTicketForm(null)
        }} />}
      {selectedCitation && <CitationDialog citation={selectedCitation} onClose={() => setSelectedCitation(null)} />}
    </main>
  )
}

export default App
