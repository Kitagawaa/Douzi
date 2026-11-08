import type { TicketPreviewState } from '../types/chat'

export function TicketPreview({ preview, busy, error, onDecide }: {
  preview: TicketPreviewState
  busy: boolean
  error: string
  onDecide: (confirmed: boolean) => void
}) {
  return <section className="ticket-preview" aria-label="工单预览" aria-busy={busy}>
    <h3>工单预览</h3>
    <dl className="citation-meta">
      <div><dt>工单类型</dt><dd>{preview.ticket.ticket_type}</dd></div>
      <div><dt>问题描述</dt><dd className="ticket-preview-description">{preview.ticket.description}</dd></div>
    </dl>
    {preview.status === 'pending' ? <>
      <p className="order-picker-hint">确认后将提交给客服处理。</p>
      <div className="ticket-preview-actions">
        <button type="button" className="kb-button" disabled={busy} onClick={() => onDecide(true)}>{busy ? '处理中…' : '确认提交'}</button>
        <button type="button" className="kb-button kb-button--secondary" disabled={busy} onClick={() => onDecide(false)}>取消</button>
      </div>
      {error && <p className="kb-error" role="alert">{error}</p>}
    </> : <p role="status">{preview.status === 'confirmed' ? '已确认提交，请查看下方处理结果。' : '已取消，未提交工单。'}</p>}
  </section>
}
