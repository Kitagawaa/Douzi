import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { deleteKnowledgeChunk, deleteKnowledgeFile, getKnowledgeFiles, getFileChunks } from '../api/knowledge-base'
import type { KnowledgeFile, FileChunks } from '../types/knowledge-base'
import { KnowledgeStatusPanel } from './KnowledgeStatusPanel'
import { UploadMarkdownDialog } from './UploadMarkdownDialog'

const TYPE_LABELS: Record<string, string> = {
  faq: '常见问答', policy: '政策条款', manual: '售后手册', spec: '商品规格', mined: '历史抽取',
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : '知识库数据加载失败，请稍后重试。'
}

export function KnowledgeBasePage() {
  const dialogRef = useRef<HTMLDialogElement>(null)
  const fileDialogRef = useRef<HTMLDialogElement>(null)
  const chunkDialogRef = useRef<HTMLDialogElement>(null)
  const [revision, setRevision] = useState(0)
  const [selectedFile, setSelectedFile] = useState<string | null>(null)
  const [filesResult, setFilesResult] = useState<{
    revision: number; files: KnowledgeFile[]; error: string
  } | null>(null)
  const [chunksResult, setChunksResult] = useState<{
    revision: number; file: string; data: FileChunks | null; error: string
  } | null>(null)
  const [confirmingChunkId, setConfirmingChunkId] = useState<number | null>(null)
  const [deletingChunkId, setDeletingChunkId] = useState<number | null>(null)
  const [deleteError, setDeleteError] = useState('')
  const [confirmingFile, setConfirmingFile] = useState<string | null>(null)
  const [deletingFile, setDeletingFile] = useState(false)
  const [fileDeleteError, setFileDeleteError] = useState('')
  const [uploadOpen, setUploadOpen] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    getKnowledgeFiles(controller.signal)
      .then((files) => {
        if (!controller.signal.aborted) {
          setFilesResult({ revision, files, error: '' })
          // 文件被删除后取消选择，避免继续展示不存在的文件。
          setSelectedFile((file) => files.some((item) => item.source_file === file) ? file : null)
        }
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setFilesResult({ revision, files: [], error: errorText(reason) })
      })
    return () => controller.abort()
  }, [revision])

  useEffect(() => {
    if (!selectedFile) return
    const controller = new AbortController()
    getFileChunks(selectedFile, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setChunksResult({ revision, file: selectedFile, data, error: '' })
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setChunksResult({ revision, file: selectedFile, data: null, error: errorText(reason) })
      })
    return () => controller.abort()
  }, [selectedFile, revision])

  useEffect(() => {
    if (!selectedFile) return
    // 原生弹窗限制焦点范围，关闭后焦点返回查看按钮。
    const dialog = dialogRef.current
    dialog?.showModal()
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      dialog?.close()
      document.body.style.overflow = previousOverflow
    }
  }, [selectedFile])

  useEffect(() => {
    if (!confirmingFile) return
    const dialog = fileDialogRef.current
    dialog?.showModal()
    return () => dialog?.close()
  }, [confirmingFile])

  useEffect(() => {
    if (confirmingChunkId === null) return
    const dialog = chunkDialogRef.current
    if (dialog && !dialog.open) dialog.showModal()
  }, [confirmingChunkId])

  // 只展示与当前选择、刷新批次一致的结果，防止旧请求覆盖新内容。
  const loading = filesResult?.revision !== revision
  const files = loading ? [] : filesResult.files
  const error = loading ? '' : filesResult.error
  const chunksLoading = !!selectedFile && (chunksResult?.file !== selectedFile || chunksResult?.revision !== revision)
  const detail = chunksLoading ? null : chunksResult
  const confirmingChunk = detail?.data?.chunks.find((chunk) => chunk.id === confirmingChunkId)

  function refreshData() {
    setRevision((value) => value + 1)
  }

  async function confirmDelete(chunkId: number) {
    if (!selectedFile || deletingChunkId !== null) return
    setDeletingChunkId(chunkId)
    setDeleteError('')
    try {
      await deleteKnowledgeChunk(selectedFile, chunkId)
      chunkDialogRef.current?.close()
      refreshData()
    } catch (reason: unknown) {
      setDeleteError(errorText(reason))
    } finally {
      setDeletingChunkId(null)
    }
  }

  async function confirmDeleteFile() {
    if (!confirmingFile || deletingFile) return
    setDeletingFile(true)
    setFileDeleteError('')
    try {
      await deleteKnowledgeFile(confirmingFile)
      setConfirmingFile(null)
      refreshData()
    } catch (reason: unknown) {
      setFileDeleteError(errorText(reason))
    } finally {
      setDeletingFile(false)
    }
  }

  return (
    <section className="knowledge-page" aria-labelledby="knowledge-title">
      <header className="knowledge-heading">
        <div><h1 id="knowledge-title">知识库</h1><p>查看已入库的知识来源与切块</p></div>
        <div className="knowledge-heading-actions">
          <button className="kb-button" type="button" onClick={() => setUploadOpen(true)}>上传材料</button>
          <button className="kb-button" type="button" disabled={loading || chunksLoading || deletingFile} onClick={refreshData}>
            {loading ? '读取中…' : '刷新数据'}
          </button>
        </div>
      </header>

      {uploadOpen && <UploadMarkdownDialog onClose={() => setUploadOpen(false)} onUploaded={refreshData} />}

      <KnowledgeStatusPanel revision={revision} onRefresh={refreshData} />

      <section className="kb-section" aria-labelledby="knowledge-files-title" aria-busy={loading}>
        <div className="kb-section-heading">
          <h2 id="knowledge-files-title">知识来源</h2>
          {!loading && !error && <span className="kb-summary">{files.length} 个来源</span>}
        </div>
        <p className="kb-description">来自已保存的知识库数据，字符数为各切块正文的总和。</p>
        {error ? <p className="kb-error" role="alert">{error}</p> : loading ? <p className="kb-empty" role="status">正在读取知识来源…</p> : files.length === 0 ? <p className="kb-empty">暂无已入库的知识来源。</p> : (
          <div className="kb-table-scroll">
            <table className="knowledge-files-table">
              <thead><tr><th scope="col">来源名称</th><th scope="col">类型</th><th scope="col">正文字符数</th><th scope="col">操作</th></tr></thead>
              <tbody>{files.map((item) => (
                <tr key={`${item.source_file}:${item.content_type}`} className={selectedFile === item.source_file ? 'knowledge-file--selected' : undefined}>
                  <td className="knowledge-file-name">{item.source_file}</td>
                  <td><span className="kb-type">{TYPE_LABELS[item.content_type ?? ''] ?? item.content_type ?? '未分类'}</span></td>
                  <td>{item.chars.toLocaleString()}</td>
                  <td><div className="knowledge-file-actions">
                    <button className="kb-button kb-button--small knowledge-view-button" type="button" disabled={deletingFile}
                      aria-label={`查看 ${item.source_file}`} aria-haspopup="dialog"
                      onClick={() => { setChunksResult(null); setSelectedFile(item.source_file) }}>查看</button>
                    <button className="kb-button kb-button--small knowledge-delete-button" type="button" disabled={deletingFile}
                      aria-label={`删除来源 ${item.source_file}`}
                      onClick={() => { setConfirmingFile(item.source_file); setFileDeleteError('') }}>删除来源</button>
                  </div></td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        )}
      </section>

      {confirmingFile && <dialog ref={fileDialogRef} className="knowledge-delete-modal" aria-labelledby="delete-file-title"
        onCancel={(event) => { if (deletingFile) event.preventDefault() }}
        onClose={() => { setConfirmingFile(null); setFileDeleteError('') }}
        onClick={(event) => {
          if (deletingFile || event.target !== event.currentTarget) return
          const bounds = event.currentTarget.getBoundingClientRect()
          if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) {
            event.currentTarget.close()
          }
        }}>
          <h2 id="delete-file-title">删除知识来源</h2>
          <p>确定删除「{confirmingFile}」吗？将删除 {files.find((file) => file.source_file === confirmingFile)?.chunks ?? '该来源所有'} 个知识块及其向量，此操作无法撤销。</p>
          <div className="knowledge-delete-confirm-actions">
            <button className="kb-button kb-button--small" type="button" autoFocus disabled={deletingFile}
              onClick={() => fileDialogRef.current?.close()}>取消</button>
            <button className="kb-button kb-button--small knowledge-delete-button" type="button"
              disabled={deletingFile} onClick={() => void confirmDeleteFile()}>
              {deletingFile ? '删除中…' : '确认删除来源'}
            </button>
          </div>
          {fileDeleteError && <p className="kb-error" role="alert">{fileDeleteError}</p>}
      </dialog>}

      {selectedFile && confirmingChunkId !== null && <dialog ref={chunkDialogRef} className="knowledge-delete-modal" aria-labelledby="delete-chunk-title"
        onCancel={(event) => { if (deletingChunkId !== null) event.preventDefault() }}
        onClose={() => { setConfirmingChunkId(null); setDeleteError('') }}>
        <h2 id="delete-chunk-title">删除知识块</h2>
        <p>确定删除「{confirmingChunk?.questions ?? `#${confirmingChunkId}`}」吗？将删除此知识块及其向量，此操作无法撤销。</p>
        <div className="knowledge-delete-confirm-actions">
          <button className="kb-button kb-button--small" type="button" autoFocus disabled={deletingChunkId !== null}
            onClick={() => chunkDialogRef.current?.close()}>取消</button>
          <button className="kb-button kb-button--small knowledge-delete-button" type="button"
            disabled={deletingChunkId !== null} onClick={() => void confirmDelete(confirmingChunkId)}>
            {deletingChunkId !== null ? '删除中…' : '确认删除此块'}
          </button>
        </div>
        {deleteError && <p className="kb-error" role="alert">{deleteError}</p>}
      </dialog>}

      {selectedFile && <dialog ref={dialogRef} className="knowledge-modal" aria-labelledby="file-chunks-title"
        onClose={() => setSelectedFile(null)}
        onClick={(event) => {
          if (event.target !== event.currentTarget) return
          const bounds = event.currentTarget.getBoundingClientRect()
          if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) {
            event.currentTarget.close()
          }
        }}>
        <div className="knowledge-modal-header">
        <div className="kb-section-heading">
          <div><h2 id="file-chunks-title">{selectedFile}</h2><p className="knowledge-file-caption">已保存的知识块</p></div>
          <div className="knowledge-modal-actions">
            {detail?.data && <span className="kb-summary">共 {detail.data.total} 块</span>}
            <button className="kb-button kb-button--small" type="button" autoFocus onClick={() => dialogRef.current?.close()}>关闭</button>
          </div>
        </div>
        </div>
        <div className="knowledge-modal-body" aria-busy={chunksLoading}>
        {chunksLoading ? <p className="kb-empty" role="status">正在读取知识块…</p> : detail?.error ? <p className="kb-error" role="alert">{detail.error}</p> : detail?.data && (
          detail.data.chunks.length === 0 ? <p className="kb-empty">此文件暂无知识块。</p> : <div className="knowledge-chunks">{detail.data.chunks.map((chunk) => (
            <article className="knowledge-chunk" key={chunk.id}>
              <header>
                <h3>{chunk.questions}</h3>
                <div className="knowledge-chunk-actions">
                  <span className={`kb-type${chunk.vectorize_status === 'pending' ? ' chunk-status--pending' : ''}`}>
                    {chunk.vectorize_status === 'done' ? '已向量化' : chunk.vectorize_status === 'pending' ? '待向量化' : chunk.vectorize_status}
                  </span>
                  <button className="kb-button kb-button--small knowledge-delete-button" type="button"
                    disabled={deletingChunkId !== null}
                    onClick={() => { setConfirmingChunkId(chunk.id); setDeleteError('') }}>
                    删除此块
                  </button>
                </div>
              </header>
              <p className="chunk-path">{chunk.section_path || '无章节路径'}</p>
              <div className="kb-markdown"><ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml>{chunk.answer}</ReactMarkdown></div>
            </article>
          ))}</div>
        )}
        </div>
      </dialog>}
    </section>
  )
}
