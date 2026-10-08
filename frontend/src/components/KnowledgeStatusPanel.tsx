import { useEffect, useState } from 'react'

import { getKnowledgeStatus, vectorizeKnowledge } from '../api/knowledge-base'
import type { KnowledgeStatus } from '../types/knowledge-base'

export function KnowledgeStatusPanel({ revision, onRefresh }: { revision: number; onRefresh: () => void }) {
  const [vectorizing, setVectorizing] = useState(false)
  const [operationMessage, setOperationMessage] = useState('')
  const [operationError, setOperationError] = useState('')
  const [result, setResult] = useState<{
    revision: number
    data: KnowledgeStatus | null
    error: string
  } | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    getKnowledgeStatus(controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setResult({ revision, data, error: '' })
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setResult({
          revision, data: null,
          error: error instanceof Error ? error.message : '知识库状态读取失败，请稍后重试。',
        })
      })
    return () => controller.abort()
  }, [revision])

  // 刷新时隐藏上一轮结果，避免把旧数量显示为本次查询结果。
  const loading = result?.revision !== revision

  async function vectorize() {
    if (vectorizing) return
    setVectorizing(true)
    setOperationMessage('')
    setOperationError('')
    try {
      const { completed } = await vectorizeKnowledge()
      setOperationMessage(completed > 0 ? `本次完成 ${completed} 块向量化。` : '没有待向量化的知识块。')
    } catch (error: unknown) {
      setOperationError(error instanceof Error ? error.message : '向量化失败，请刷新状态后检查剩余待处理块。')
    } finally {
      setVectorizing(false)
      // 失败也要刷新：部分块可能已经完成并提交。
      onRefresh()
    }
  }

  return (
    <section className="kb-section" aria-labelledby="knowledge-status-title" aria-busy={loading}>
      <div className="kb-section-heading">
        <h2 id="knowledge-status-title">知识库状态</h2>
        <button className="kb-button" type="button"
          disabled={vectorizing || loading || !result?.data || result.data.pending === 0}
          onClick={vectorize}>
          {vectorizing ? '正在向量化…' : '向量化待处理块'}
        </button>
      </div>
      <p className="kb-description">统计已入库的 PostgreSQL 知识块。已完成表示向量化状态已回填，尚未核对 Milvus 数据。</p>
      {loading ? <p className="kb-empty" role="status">正在读取知识库状态…</p> : result.error ? (
        <p className="kb-error" role="alert">{result.error}</p>
      ) : result.data && (
        <dl className="kb-status-counts">
          <div><dt>知识块总数</dt><dd>{result.data.total.toLocaleString()}</dd></div>
          <div><dt>待向量化</dt><dd>{result.data.pending.toLocaleString()}</dd></div>
          <div><dt>已完成向量化</dt><dd>{result.data.done.toLocaleString()}</dd></div>
        </dl>
      )}
      {vectorizing && <p className="kb-description" role="status">正在处理待向量化知识块，请等待结果…</p>}
      {operationMessage && <p className="kb-description" role="status">{operationMessage}</p>}
      {operationError && <p className="kb-error" role="alert">{operationError}</p>}
    </section>
  )
}
