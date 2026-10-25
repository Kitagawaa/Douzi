import { useEffect, useRef } from 'react'

import type { CandidateReviewAction, MiningCandidate } from '../types/knowledge-base'

export function MiningReviewDialog({ candidate, action, busy, onConfirm, onClose }: {
  candidate: MiningCandidate; action: CandidateReviewAction; busy: boolean
  onConfirm: () => void; onClose: () => void
}) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const approving = action === 'approve'

  useEffect(() => {
    const dialog = dialogRef.current
    if (dialog && !dialog.open) dialog.showModal()
    // 原生弹窗卸载即移除，不在 StrictMode 的 effect 清理阶段 close。
  }, [])

  return <dialog ref={dialogRef} className="knowledge-modal mining-review-dialog" aria-labelledby="mining-review-title"
    aria-describedby="mining-review-description" aria-busy={busy}
    onCancel={(event) => { if (busy) event.preventDefault() }} onClose={() => { if (!busy) onClose() }}>
    <header className="knowledge-modal-header"><h2 id="mining-review-title">{approving ? '采纳候选' : '弃用候选'}</h2></header>
    <div className="knowledge-modal-body">
      <p id="mining-review-description" className="mining-review-description">{approving
        ? '确认采纳这条问答？采纳后将写入知识库并向量化。'
        : '确认弃用这条问答？记录会保留，并移入“已弃用”。'}</p>
      <div className="mining-review-preview"><h3>{candidate.question}</h3><p>{candidate.answer}</p></div>
      {busy && <p className="mining-extraction-note" role="status">{approving ? '正在入库并向量化，请等待处理结果。' : '正在保存审核结果…'}</p>}
    </div>
    <footer className="mining-review-footer">
      <button className="kb-button" type="button" autoFocus disabled={busy} onClick={() => dialogRef.current?.close()}>取消</button>
      <button className="kb-button mining-primary" type="button" disabled={busy} onClick={onConfirm}>
        {busy ? '处理中…' : approving ? '确认采纳' : '确认弃用'}
      </button>
    </footer>
  </dialog>
}
