import { useState } from 'react'

import { auditVectorStore } from '../api/knowledge-base'
import type { VectorStoreAudit } from '../types/knowledge-base'

export function VectorAuditPanel() {
  const [checking, setChecking] = useState(false)
  const [result, setResult] = useState<VectorStoreAudit | null>(null)
  const [error, setError] = useState('')
  const [checkedAt, setCheckedAt] = useState('')

  async function check() {
    if (checking) return
    setChecking(true)
    setResult(null)
    setError('')
    try {
      setResult(await auditVectorStore())
      setCheckedAt(new Date().toLocaleString())
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '向量库核对失败，请稍后重试。')
    } finally {
      setChecking(false)
    }
  }

  const matched = result && result.missing_count === 0 && result.orphan_count === 0

  return <section className="kb-section" aria-labelledby="vector-audit-title" aria-busy={checking}>
    <div className="kb-section-heading">
      <h2 id="vector-audit-title">知识块 ID 核对</h2>
      <button className="kb-button" type="button" disabled={checking} onClick={check}>
        {checking ? '正在核对…' : '核对数据'}
      </button>
    </div>
    <p className="kb-description">检查每个已完成知识块是否有对应向量，以及向量库是否有多余的 ID。</p>
    <div aria-live="polite">
      {checking ? <p className="kb-empty" role="status">正在读取并比对知识块 ID…</p>
        : error ? <p className="kb-error" role="alert">{error}</p>
        : result ? <>
          <p className="vector-audit-verdict">{!result.exists ? 'Milvus 集合尚未创建' : matched ? '知识块 ID 一致' : '发现 ID 差异'}</p>
          <p className="kb-description">本次读取：PostgreSQL 已完成 {result.done} 块 · Milvus 向量 ID {result.vector_count} 个</p>
          <div className="vector-audit-counts">
            <div>
              <h3>缺少向量 · {result.missing_count}</h3>
              <p>PostgreSQL 已完成，Milvus 中没有对应 ID。</p>
              <p className="vector-audit-ids">{result.missing_ids.length ? result.missing_ids.join('、') : '无'}</p>
              {result.missing_count > result.missing_ids.length && <p>仅展示前 20 个 ID。</p>}
            </div>
            <div>
              <h3>多余向量 · {result.orphan_count}</h3>
              <p>Milvus 有此 ID，PostgreSQL 中不存在或尚未标记完成。</p>
              <p className="vector-audit-ids">{result.orphan_ids.length ? result.orphan_ids.join('、') : '无'}</p>
              {result.orphan_count > result.orphan_ids.length && <p>仅展示前 20 个 ID。</p>}
            </div>
          </div>
          <p className="vector-status-note">检查时间：{checkedAt}。本次只核对 ID，内容是否一致尚未核对；检查期间上传或删除数据可能影响结果。</p>
        </> : <p className="kb-empty">点击“核对数据”开始检查。</p>}
    </div>
  </section>
}
