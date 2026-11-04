import { type FormEvent, useEffect, useRef, useState } from 'react'

import { createTicket } from '../api/chat'
import type { TicketDraft, TicketResult, TicketType } from '../types/chat'


export function TicketDialog({ draft, userId, conversationId, onClose, onCreated }: {
  draft: TicketDraft
  userId: string
  conversationId: number
  onClose: () => void
  onCreated: (ticket: TicketResult) => void
}) {
  const [ticketType, setTicketType] = useState<TicketType>(draft.ticket_type ?? '咨询')
  const [description, setDescription] = useState(draft.description ?? '')
  const [reason, setReason] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const submitting = useRef(false)
  const dialogRef = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    const dialog = dialogRef.current
    if (dialog && !dialog.open) dialog.showModal()
    const overflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { document.body.style.overflow = overflow }
  }, [])

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (submitting.current) return
    if (!description.trim()) { setError('请填写问题描述。'); return }
    if (ticketType === '退款' && (!draft.order_id || !reason)) {
      setError('退款工单需要订单号和退款原因，请先在聊天中选择订单。')
      return
    }
    submitting.current = true
    setBusy(true)
    setError('')
    try {
      const ticket = await createTicket({
        user_id: userId, conversation_id: conversationId, ticket_type: ticketType,
        description: description.trim(),
        ...(draft.order_id ? { order_id: draft.order_id } : {}),
        ...(ticketType === '退款' ? { reason } : {}),
      })
      onCreated(ticket)
    } catch (error) {
      setError(error instanceof Error ? error.message : '工单创建失败，请稍后重试。')
    } finally {
      submitting.current = false
      setBusy(false)
    }
  }

  return <dialog ref={dialogRef} className="knowledge-modal ticket-dialog" aria-labelledby="ticket-title"
    onCancel={(event) => { event.preventDefault(); if (!submitting.current) onClose() }}>
    <header className="knowledge-modal-header">
      <h2 id="ticket-title">创建工单</h2>
      <p className="ticket-hint">提交后登记为待处理工单，由客服跟进。</p>
    </header>
    <form className="knowledge-modal-body ticket-form" onSubmit={handleSubmit}>
      <label>工单类型
        <select value={ticketType} disabled={busy} onChange={(event) => setTicketType(event.target.value as TicketType)}>
          {(['退款', '售后', '投诉', '咨询'] as const).map((type) =>
            <option key={type} value={type} disabled={type === '退款' && !draft.order_id}>{type}</option>)}
        </select>
      </label>
      {draft.order_id && <label>订单号<input value={draft.order_id} readOnly /></label>}
      {ticketType === '退款' && <label>退款原因
        <select value={reason} required disabled={busy} onChange={(event) => setReason(event.target.value)}>
          <option value="" disabled>请选择退款原因</option>
          {['七天无理由', '质量问题', '发错货', '不想要了', '其他'].map((value) =>
            <option key={value} value={value}>{value}</option>)}
        </select>
      </label>}
      <label>问题描述
        <textarea value={description} required disabled={busy} rows={4} placeholder="请描述需要客服跟进的问题"
          onChange={(event) => setDescription(event.target.value)} />
      </label>
      {error && <p className="kb-error" role="alert">{error}</p>}
      <div className="ticket-actions">
        <button className="kb-button" type="button" disabled={busy} onClick={onClose}>取消</button>
        <button className="kb-button" type="submit" disabled={busy}>{busy ? '提交中…' : '提交工单'}</button>
      </div>
    </form>
  </dialog>
}
