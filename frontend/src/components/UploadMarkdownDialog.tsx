import { useEffect, useRef, useState } from 'react'

import { uploadMarkdown } from '../api/knowledge-base'
import type { UploadResult } from '../types/knowledge-base'

const MAX_FILE_BYTES = 2 * 1024 * 1024

export function UploadMarkdownDialog({ onClose, onUploaded }: { onClose: () => void; onUploaded: () => void }) {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [contentType, setContentType] = useState('')
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<UploadResult | null>(null)

  useEffect(() => {
    const dialog = dialogRef.current
    if (dialog && !dialog.open) dialog.showModal()
  }, [])

  function chooseFile(next: File | undefined) {
    setError('')
    setResult(null)
    if (!next) return
    if (!next.name.toLowerCase().endsWith('.md')) {
      setFile(null)
      setError('目前只支持 .md 文件。')
    } else if (next.size > MAX_FILE_BYTES) {
      setFile(null)
      setError('Markdown 文件不能超过 2 MB。')
    } else {
      setFile(next)
    }
  }

  function handleDrop(event: React.DragEvent<HTMLDialogElement>) {
    event.preventDefault()
    setDragging(false)
    if (uploading || result) return
    const dropped = event.dataTransfer.files[0]
      ?? Array.from(event.dataTransfer.items).map((item) => item.getAsFile()).find((item) => item !== null)
    if (!dropped) {
      setError('没有识别到文件。请从访达拖入 .md 文件，或点击“选择文件”。')
      return
    }
    chooseFile(dropped)
  }

  async function submit(event: React.SubmitEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file || !contentType.trim() || uploading || result) return
    setUploading(true)
    setError('')
    try {
      const uploaded = await uploadMarkdown(file, contentType.trim())
      setResult(uploaded)
      onUploaded()
    } catch (reason: unknown) {
      setError(reason instanceof Error ? reason.message : '上传失败，请稍后重试。')
    } finally {
      setUploading(false)
    }
  }

  return <dialog ref={dialogRef} className="knowledge-upload-modal" aria-labelledby="upload-markdown-title"
    onCancel={(event) => { if (uploading) event.preventDefault() }}
    onClose={onClose}
    onDragOver={(event) => {
      event.preventDefault()
      event.dataTransfer.dropEffect = 'copy'
      if (!uploading && !result) setDragging(true)
    }}
    onDragLeave={(event) => {
      if (!event.currentTarget.contains(event.relatedTarget as Node)) setDragging(false)
    }}
    onDrop={handleDrop}>
    <form onSubmit={(event) => void submit(event)}>
      <div className="knowledge-upload-header">
        <div><h2 id="upload-markdown-title">上传材料</h2><p>选择一份 Markdown 文件，确认后切块并向量化。</p></div>
        <button className="kb-button kb-button--small" type="button" disabled={uploading} onClick={() => dialogRef.current?.close()}>关闭</button>
      </div>
      <div className="knowledge-upload-body">
        <input ref={inputRef} type="file" accept=".md,text/markdown" className="knowledge-upload-input" tabIndex={-1}
          aria-label="选择 Markdown 文件" disabled={uploading || !!result}
          onChange={(event) => chooseFile(event.currentTarget.files?.[0])} />
        <div className={`knowledge-upload-dropzone${dragging ? ' knowledge-upload-dropzone--dragging' : ''}`}>
          <p aria-live="polite">{file ? file.name : '拖入弹窗任意位置，或点击按钮选择 .md 文件'}</p>
          <button className="kb-button" type="button" disabled={uploading || !!result} onClick={() => inputRef.current?.click()}>选择文件</button>
          <small>仅支持 UTF-8 Markdown，最大 2 MB</small>
        </div>
        <label className="knowledge-upload-field">知识类型
          <input type="text" value={contentType} onChange={(event) => setContentType(event.target.value)}
            placeholder="例如：配送规则、使用说明" maxLength={32} disabled={uploading || !!result} required />
        </label>
        <div className="knowledge-upload-details">
          <div><span>切块方式</span><strong>标题分节 · 长正文 400 字 · 表格最多 20 行</strong></div>
          <div><span>向量模型</span><strong>Qwen/Qwen3-Embedding-0.6B · 1024 维</strong></div>
        </div>
        {uploading && <p className="kb-description" role="status">正在切块和向量化，请等待结果…</p>}
        {error && <p className="kb-error" role="alert">{error}</p>}
        {result && <p className={result.warning ? 'kb-error' : 'knowledge-upload-success'} role="status">
          {result.imported === 0 ? `没有新增知识块，已跳过 ${result.skipped} 个重复块。`
            : `${result.source_file} 新增 ${result.imported} 块，跳过 ${result.skipped} 块。${result.vectorized === null
              ? '暂时无法查询向量化完成数。' : `已向量化 ${result.vectorized} 块。`}`}
          {result.warning && ` ${result.warning}`}
        </p>}
      </div>
      <div className="knowledge-upload-actions">
        <button className="kb-button" type="submit" disabled={!file || !contentType.trim() || uploading || !!result}>
          {uploading ? '处理中…' : '确认上传并向量化'}
        </button>
      </div>
    </form>
  </dialog>
}
