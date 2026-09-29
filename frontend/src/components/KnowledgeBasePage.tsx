import { useEffect, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { getMaterials, getMaterialPreview } from '../api/knowledge-base'
import type { SourceMaterial, SourcePreview } from '../types/knowledge-base'

const TYPE_LABELS: Record<string, string> = {
  faq: '常见问答', policy: '政策条款', manual: '售后手册', spec: '商品规格',
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : '材料加载失败，请稍后重试。'
}

export function KnowledgeBasePage() {
  const [materials, setMaterials] = useState<SourceMaterial[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  const [selectedFile, setSelectedFile] = useState<string | null>(null)
  const [preview, setPreview] = useState<SourcePreview | null>(null)
  const [previewLoading, setPreviewLoading] = useState(false)
  const [previewError, setPreviewError] = useState('')
  const [view, setView] = useState<'original' | 'chunks'>('original')

  useEffect(() => {
    const controller = new AbortController()
    getMaterials(controller.signal)
      .then((result) => { if (!controller.signal.aborted) setMaterials(result) })
      .catch((reason: unknown) => { if (!controller.signal.aborted) setError(errorText(reason)) })
      .finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [revision])

  useEffect(() => {
    if (!selectedFile) return
    const controller = new AbortController()
    getMaterialPreview(selectedFile, controller.signal)
      .then((result) => { if (!controller.signal.aborted) setPreview(result) })
      .catch((reason: unknown) => { if (!controller.signal.aborted) setPreviewError(errorText(reason)) })
      .finally(() => { if (!controller.signal.aborted) setPreviewLoading(false) })
    return () => controller.abort()
  }, [selectedFile, revision])

  const totalChunks = materials.reduce((total, item) => total + (item.chunks ?? 0), 0)
  const incomplete = materials.some((item) => item.chunks === null)

  function refreshMaterials() {
    setLoading(true)
    setError('')
    if (selectedFile) {
      setPreview(null)
      setPreviewError('')
      setPreviewLoading(true)
    }
    setRevision((value) => value + 1)
  }

  function selectMaterial(file: string) {
    setView('original')
    if (file === selectedFile) return
    setPreview(null)
    setPreviewError('')
    setPreviewLoading(true)
    setSelectedFile(file)
  }

  return (
    <section className="knowledge-page" aria-labelledby="knowledge-title">
      <header className="knowledge-heading">
        <div>
          <h1 id="knowledge-title">知识库</h1>
          <p>查看知识材料原文与切块结果</p>
        </div>
        <button className="kb-button" type="button" disabled={loading || previewLoading} onClick={refreshMaterials}>
          {loading ? '读取中…' : '刷新材料'}
        </button>
      </header>

      <section className="kb-section" aria-labelledby="materials-title" aria-busy={loading}>
        <div className="kb-section-heading">
          <h2 id="materials-title">材料清单</h2>
          {!loading && !error && <span className="kb-summary">{materials.length} 份材料 · {incomplete ? '已读取 ' : '共 '}{totalChunks} 块</span>}
        </div>
        <p className="kb-description">切块数根据当前文件计算，不代表已入库数量。</p>
        {error ? <p className="kb-error" role="alert">{error}</p> : loading ? <p className="kb-empty" role="status">正在读取材料…</p> : materials.length === 0 ? <p className="kb-empty">暂无知识材料。</p> : (
          <div className="kb-table-scroll">
            <table className="materials-table">
              <thead><tr><th scope="col">文件</th><th scope="col">类型</th><th scope="col">字符</th><th scope="col">行数</th><th scope="col">切块数</th><th scope="col">操作</th></tr></thead>
              <tbody>{materials.map((item) => (
                <tr key={item.file} className={selectedFile === item.file ? 'material-row--selected' : undefined}>
                  <td><span className="material-filename">{item.file}</span>{item.error && <span className="material-error">{item.error}</span>}</td>
                  <td><span className="kb-type" title={item.content_type}>{TYPE_LABELS[item.content_type] ?? item.content_type}</span></td>
                  <td>{item.chars?.toLocaleString() ?? '—'}</td><td>{item.lines ?? '—'}</td><td>{item.chunks ?? '—'}</td>
                  <td><button className="kb-button kb-button--small" type="button" disabled={!item.present || !!item.error} aria-label={`查看 ${item.file}`} onClick={() => selectMaterial(item.file)}>查看</button></td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        )}
      </section>

      {selectedFile && <section className="kb-section material-preview" aria-labelledby="preview-title" aria-busy={previewLoading}>
        <div className="kb-section-heading">
          <div><h2 id="preview-title">材料查看</h2><p className="preview-filename">{selectedFile}</p></div>
          <div className="preview-tabs" role="group" aria-label="预览方式">
            <button type="button" aria-pressed={view === 'original'} onClick={() => setView('original')}>原文</button>
            <button type="button" aria-pressed={view === 'chunks'} onClick={() => setView('chunks')}>切块结果{preview ? ` · ${preview.total}` : ''}</button>
          </div>
        </div>
        {previewLoading ? <p className="kb-empty" role="status">正在读取材料内容…</p> : previewError ? <p className="kb-error" role="alert">{previewError}</p> : preview && (
          view === 'original' ? <div className="kb-markdown original-preview"><ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml>{preview.markdown}</ReactMarkdown></div> : preview.chunks.length === 0 ? <p className="kb-empty">此材料没有可切分的正文。</p> : <div className="preview-chunks">{preview.chunks.map((chunk) => (
            <article className="preview-chunk" key={chunk.index}>
              <header><h3><span className="chunk-index">{chunk.index}</span>{chunk.questions}</h3><span className="chunk-chars">{chunk.chars} 字符</span></header>
              <p className="chunk-path">{chunk.section_path || '无标题路径'}</p>
              <div className="chunk-metadata">
                <span>分类：{chunk.category}</span><span>类型：{TYPE_LABELS[chunk.content_type] ?? chunk.content_type}</span>
                {chunk.is_table && <span className="kb-type" title="按完整数据行保留或拆分，每块带有表头">表格块</span>}
                {chunk.is_long_text_split && <span className="kb-type" title="正文超过长度限制后拆出的块">长文拆分</span>}
                {chunk.has_sentence_overlap && <span className="kb-type" title="开头补充了上一块结尾的完整句子">句子重叠</span>}
                {chunk.is_key_clause && <span className="kb-type">关键条款</span>}
              </div>
              <div className="kb-markdown"><ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml>{chunk.answer}</ReactMarkdown></div>
            </article>
          ))}</div>
        )}
      </section>}
    </section>
  )
}
