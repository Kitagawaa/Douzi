import { useEffect, useRef, useState } from 'react'

import { getCandidateConversation } from '../api/knowledge-base'
import type { CandidateReviewAction, MiningCandidate, SourceConversation } from '../types/knowledge-base'

export function MiningCandidateDialog({ candidate, statusLabel, busy, onReview, onClose }: {
  candidate: MiningCandidate; statusLabel: string; busy: boolean
  onReview: (action: CandidateReviewAction) => void; onClose: () => void
}) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const [revision, setRevision] = useState(0)
  const [result, setResult] = useState<{
    revision: number; data: SourceConversation | null; error: string
  } | null>(null)

  useEffect(() => {
    const dialog = dialogRef.current
    if (dialog && !dialog.open) dialog.showModal()
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    // 卸载会移除 dialog；不在 effect 清理中 close，避免 StrictMode 误触发关闭事件。
    return () => { document.body.style.overflow = previousOverflow }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    getCandidateConversation(candidate.id, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setResult({ revision, data, error: '' })
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setResult({
          revision, data: null,
          error: error instanceof Error ? error.message : '来源对话加载失败，请稍后重试。',
        })
      })
    // 关闭、切换候选或重试时取消旧请求，已关闭的弹窗不再接收结果。
    return () => controller.abort()
  }, [candidate.id, revision])

  const loading = result?.revision !== revision
  const data = loading ? null : result?.data
  const error = loading ? '' : result?.error

  return <dialog ref={dialogRef} className="knowledge-modal mining-detail" aria-labelledby="mining-detail-title" onClose={onClose}>
    <header className="knowledge-modal-header">
      <div className="kb-section-heading">
        <h2 id="mining-detail-title">候选详情</h2>
        <button className="kb-button kb-button--small" type="button" autoFocus disabled={busy} onClick={() => dialogRef.current?.close()}>关闭</button>
      </div>
    </header>
    <div className="knowledge-modal-body mining-detail-body">
      <section aria-label="候选问答">
        <dl className="mining-detail-meta">
          <div><dt>状态</dt><dd>{statusLabel}</dd></div>
          <div><dt>来源</dt><dd>{candidate.source_ref || '未记录来源'}</dd></div>
          <div><dt>批次</dt><dd>{candidate.batch_no}</dd></div>
          <div><dt>抽取时间</dt><dd><time dateTime={candidate.created_at}>{new Date(candidate.created_at).toLocaleString('zh-CN')}</time></dd></div>
        </dl>
        <h3 className="mining-detail-question">{candidate.question}</h3>
        <div className="mining-detail-answer"><h4>候选答案</h4><p>{candidate.answer}</p></div>
      </section>
      <section className="mining-source-dialog" aria-labelledby="mining-source-title" aria-busy={loading}>
        <div className="kb-section-heading">
          <h3 id="mining-source-title">原始对话{data ? ` · 会话 #${data.conversation_id}` : ''}</h3>
          <button className="kb-button kb-button--small" type="button" disabled={loading} onClick={() => setRevision((value) => value + 1)}>重新加载</button>
        </div>
        <p className="kb-description">展示当前保存的用户提问与客服正文。</p>
        {loading ? <p className="kb-empty" role="status">正在加载来源对话…</p>
          : error ? <p className="kb-error" role="alert">{error}</p>
          : !data?.messages.length ? <p className="kb-empty">来源会话中暂无可展示的用户消息或客服回复。</p>
          : <ol className="mining-dialog-messages">
            {data.messages.map((message) => <li key={message.id}>
              <div><strong>{message.role === 'user' ? '用户' : '客服'}</strong><time dateTime={message.created_at}>{new Date(message.created_at).toLocaleString('zh-CN')}</time></div>
              <p>{message.content}</p>
            </li>)}
          </ol>}
      </section>
    </div>
    {candidate.status === 'kept' && <footer className="mining-review-footer">
      <button className="kb-button" type="button" disabled={busy} onClick={() => onReview('reject')}>弃用</button>
      <button className="kb-button mining-primary" type="button" disabled={busy} onClick={() => onReview('approve')}>采纳并入库</button>
    </footer>}
  </dialog>
}
