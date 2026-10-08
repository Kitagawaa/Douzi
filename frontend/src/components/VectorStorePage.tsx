import { useEffect, useState } from 'react'

import { getVectorStoreStatus } from '../api/knowledge-base'
import type { VectorStoreStatus } from '../types/knowledge-base'
import { VectorAuditPanel } from './VectorAuditPanel'

export function VectorStorePage() {
  const [revision, setRevision] = useState(0)
  const [result, setResult] = useState<{
    revision: number
    data: VectorStoreStatus | null
    error: string
  } | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    getVectorStoreStatus(controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setResult({ revision, data, error: '' })
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setResult({
          revision, data: null,
          error: error instanceof Error ? error.message : '向量库状态读取失败，请稍后重试。',
        })
      })
    return () => controller.abort()
  }, [revision])

  const loading = result?.revision !== revision
  const status = result?.data
  const verdict = !status?.exists ? '集合尚未创建'
    : status.counts_match ? '数量一致' : '数量不一致'

  return <section className="knowledge-page" aria-labelledby="vector-store-title">
    <header className="knowledge-heading">
      <div>
        <h1 id="vector-store-title">向量库</h1>
        <p>查看 Milvus 集合及其与 PostgreSQL 知识块的数量关系。</p>
      </div>
      <button className="kb-button" type="button" disabled={loading} onClick={() => setRevision((value) => value + 1)}>刷新状态</button>
    </header>

    <section className="kb-section" aria-labelledby="vector-status-title" aria-busy={loading}>
      <div className="kb-section-heading">
        <h2 id="vector-status-title">集合状态</h2>
        {!loading && status && <span className="kb-summary">{verdict}</span>}
      </div>
      <p className="kb-description">实时读取 Milvus 条数，并与 PostgreSQL 中标记为“已完成向量化”的知识块数比较。</p>
      {loading ? <p className="kb-empty" role="status">正在读取向量库状态…</p>
        : result?.error ? <p className="kb-error" role="alert">{result.error}</p>
        : status && <>
          <p className="vector-collection">集合：<strong>{status.collection}</strong> · {status.exists ? '已存在' : '未创建'}</p>
          <dl className="kb-status-counts">
            <div><dt>Milvus 向量条数</dt><dd>{status.vector_count.toLocaleString()}</dd></div>
            <div><dt>PostgreSQL 已完成</dt><dd>{status.done.toLocaleString()}</dd></div>
            <div><dt>数量差值（Milvus − PostgreSQL）</dt><dd>{status.difference > 0 ? '+' : ''}{status.difference.toLocaleString()}</dd></div>
          </dl>
          <p className="vector-status-note">{!status.exists
            ? 'Milvus 集合尚未创建。知识块入库并完成向量化后，集合会建立。'
            : status.counts_match
              ? '两边数量相同，但这不代表每条 ID 和内容都一致。'
              : '两边数量不同；请检查待处理块及向量化记录。'}</p>
          <p className="kb-description">当前还有 {status.pending.toLocaleString()} 块待向量化。</p>
        </>}
    </section>
    <VectorAuditPanel />
  </section>
}
