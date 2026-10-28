import { useEffect, useRef } from 'react'

import type { Citation } from '../types/chat'

export function CitationDialog({ citation, onClose }: {
  citation: Citation
  onClose: () => void
}) {
  const dialogRef = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    const dialog = dialogRef.current
    if (dialog && !dialog.open) dialog.showModal()
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { document.body.style.overflow = previousOverflow }
  }, [])

  return <dialog ref={dialogRef} className="knowledge-modal citation-dialog"
    aria-labelledby="citation-title" onClose={onClose}
    onClick={(event) => { if (event.target === event.currentTarget) dialogRef.current?.close() }}>
    <header className="knowledge-modal-header">
      <div className="kb-section-heading">
        <h2 id="citation-title">引用来源 [{citation.n}]</h2>
        <button className="kb-button kb-button--small" type="button" autoFocus
          onClick={() => dialogRef.current?.close()}>关闭</button>
      </div>
    </header>
    <div className="knowledge-modal-body">
      <dl className="citation-meta">
        <div><dt>来源文件</dt><dd>{citation.source_file || '未标注来源'}</dd></div>
        <div><dt>章节路径</dt><dd>{citation.section_path || '未标注章节'}</dd></div>
      </dl>
      <h3 className="citation-question">{citation.question}</h3>
      <h4 className="citation-original-label">知识原文</h4>
      <p className="citation-original">{citation.answer}</p>
    </div>
  </dialog>
}
