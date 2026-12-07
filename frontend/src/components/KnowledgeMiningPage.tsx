import { useEffect, useRef, useState, type FormEvent } from 'react'

import { extractHistory, getMiningCandidates, reviewMiningCandidate } from '../api/knowledge-base'
import type { CandidateReviewAction, CandidateStatus, ExtractionResult, MiningCandidate, MiningCandidateList } from '../types/knowledge-base'
import { MiningCandidateDialog } from './MiningCandidateDialog'
import { MiningReviewDialog } from './MiningReviewDialog'

const STATUS_TABS: { value: CandidateStatus; label: string }[] = [
  { value: 'kept', label: '待审核' },
  { value: 'approved', label: '已采纳' },
  { value: 'rejected', label: '已弃用' },
  { value: 'discarded', label: '去重丢弃' },
  { value: 'extracted', label: '未完成查重' },
]

export function KnowledgeMiningPage() {
  const [selected, setSelected] = useState<MiningCandidate | null>(null)
  const [status, setStatus] = useState<CandidateStatus>('kept')
  const [offset, setOffset] = useState(0)
  const [revision, setRevision] = useState(0)
  const [result, setResult] = useState<{
    key: string; data: MiningCandidateList | null; error: string
  } | null>(null)
  const queryKey = `${status}:${offset}:${revision}`

  useEffect(() => {
    const controller = new AbortController()
    getMiningCandidates(status, offset, controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return
        // 刷新后记录可能减少；当前页不存在时退回最后一个有效页重新查询。
        if (offset > 0 && offset >= data.total) {
          setOffset(Math.max(0, Math.ceil(data.total / 20) - 1) * 20)
          return
        }
        setResult({ key: queryKey, data, error: '' })
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setResult({
          key: queryKey, data: null,
          error: error instanceof Error ? error.message : '候选问答加载失败，请稍后重试。',
        })
      })
    // 切换状态、翻页或离开时取消旧请求，防止迟到结果覆盖当前列表。
    return () => controller.abort()
  }, [status, offset, revision, queryKey])

  const loading = result?.key !== queryKey
  const data = loading ? null : result?.data
  const error = loading ? '' : result?.error
  const pages = data ? Math.max(1, Math.ceil(data.total / 20)) : null
  const [startDate, setStartDate] = useState('')
  const [endDate, setEndDate] = useState('')
  const [limit, setLimit] = useState('')
  const [extracting, setExtracting] = useState(false)
  const [extraction, setExtraction] = useState<ExtractionResult | null>(null)
  const [extractionError, setExtractionError] = useState('')
  const submitting = useRef(false)
  const [review, setReview] = useState<{ candidate: MiningCandidate; action: CandidateReviewAction } | null>(null)
  const [reviewing, setReviewing] = useState(false)
  const [reviewNotice, setReviewNotice] = useState<{ kind: 'success' | 'warning' | 'error'; message: string } | null>(null)
  const reviewSubmitting = useRef(false)

  function requestReview(candidate: MiningCandidate, action: CandidateReviewAction) {
    if (reviewSubmitting.current || candidate.status !== 'kept') return
    setReviewNotice(null)
    setReview({ candidate, action })
  }

  async function confirmReview() {
    if (!review || reviewSubmitting.current) return
    reviewSubmitting.current = true
    setReviewing(true)
    try {
      const approval = await reviewMiningCandidate(review.candidate.id, review.action)
      if (approval) {
        const incomplete = approval.warning || approval.vectorized === null || approval.vectorized < approval.imported
        setReviewNotice({ kind: incomplete ? 'warning' : 'success', message: approval.warning || (
          approval.vectorized === null ? '已采纳入库，暂时无法确认向量化状态，请刷新知识库状态查看。'
            : incomplete ? '已采纳入库，待向量化。请在知识库页面使用“向量化待处理块”补跑。'
              : '已采纳并入库，向量化完成。'
        ) })
      } else {
        setReviewNotice({ kind: 'success', message: '已弃用，候选记录已保留。' })
      }
    } catch (error: unknown) {
      setReviewNotice({ kind: 'error', message: error instanceof Error ? error.message : '无法确认审核结果，请刷新候选状态后再操作。' })
    } finally {
      // 冲突、断连也重新查询，关闭旧详情，避免继续操作可能已处理的候选。
      setReview(null)
      setSelected(null)
      setRevision((value) => value + 1)
      reviewSubmitting.current = false
      setReviewing(false)
    }
  }

  async function handleExtract(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    // 同步拦截重复提交，按钮禁用负责展示等待状态。
    if (submitting.current) return
    submitting.current = true
    setExtracting(true)
    setExtraction(null)
    setExtractionError('')
    try {
      const completed = await extractHistory({
        start_date: startDate || undefined,
        end_date: endDate || undefined,
        limit: limit ? Number(limit) : undefined,
      })
      setExtraction(completed)
      // 候选与去重统计已由后端保存；回到待审首页并重新查询。
      setStatus('kept')
      setOffset(0)
      setRevision((value) => value + 1)
    } catch (error: unknown) {
      setExtractionError(error instanceof Error ? error.message : '无法确认抽取结果，请刷新候选列表查看。')
    } finally {
      submitting.current = false
      setExtracting(false)
    }
  }
  const rangeDescription = startDate || endDate || limit
    ? `${startDate || '不限起始日期'} 至 ${endDate || '不限结束日期'}${limit ? ` · 最多 ${limit} 个会话` : ''}`
    : '未设置条件时，全量抽取历史会话'

  return <section className="knowledge-page mining-page" aria-labelledby="mining-title">
    <header className="knowledge-heading">
      <div><h1 id="mining-title">对话知识</h1><p>从历史对话中发现可复用问答，审核后补充到知识库。</p></div>
      <button className="kb-button" type="button" disabled={loading} onClick={() => setRevision((value) => value + 1)}>刷新列表</button>
    </header>

    <section className="kb-section mining-extraction" aria-labelledby="mining-extraction-title" aria-busy={extracting}>
      <div className="kb-section-heading">
        <h2 id="mining-extraction-title">抽取历史对话</h2>
        <span className="mining-flow">AI 抽取 <span aria-hidden="true">→</span> 人工审核 <span aria-hidden="true">→</span> 知识入库</span>
      </div>
      <p className="kb-description">选择对话范围，提取政策、流程和使用说明等通用知识。</p>
      <form onSubmit={handleExtract}>
        <div className="mining-filters">
          <label>开始日期 <span>选填</span><input disabled={extracting} type="date" value={startDate} max={endDate || undefined} onChange={(event) => setStartDate(event.target.value)} /></label>
          <label>结束日期 <span>选填</span><input disabled={extracting} type="date" value={endDate} min={startDate || undefined} onChange={(event) => setEndDate(event.target.value)} /></label>
          <label>最多处理会话数 <span>选填</span><input disabled={extracting} type="number" min="1" max="10000" placeholder="不限数量" value={limit} onChange={(event) => setLimit(event.target.value)} /></label>
          <button className="kb-button mining-primary mining-start" type="submit" disabled={extracting}>
            <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d="m10 2 2.3 5.7L18 10l-5.7 2.3L10 18l-2.3-5.7L2 10l5.7-2.3L10 2Z" /></svg>
            {extracting ? '正在抽取…' : '开始抽取'}
          </button>
        </div>
        <div className="mining-filter-note">
          <p>{rangeDescription}</p>
          <button type="button" disabled={extracting} onClick={() => { setStartDate(''); setEndDate(''); setLimit('') }}>重置条件</button>
        </div>
      </form>
      {extracting && <p className="mining-extraction-note" role="status">正在分批抽取历史对话，请等待本次处理完成。</p>}
      {extractionError && <p className="kb-error" role="alert">{extractionError}</p>}
      {extraction && <div className="mining-extraction-result" aria-label="本次抽取结果" aria-live="polite">
        <p className="mining-extraction-note">{extraction.warning ? '本次抽取未全部完成' : '本次抽取完成'} · 选中 {extraction.selected} 个会话</p>
        <dl className="mining-extraction-counts">
          {[
            ['处理会话', extraction.processed], ['抽出问答', extraction.extracted],
            ['待人工审核', extraction.kept], ['去重丢弃', extraction.discarded],
          ].map(([label, count]) => <div key={label}><dt>{label}</dt><dd>{count}</dd></div>)}
        </dl>
        {extraction.warning && <p className="mining-extraction-warning" role="alert">{extraction.warning}</p>}
        {extraction.skipped_conversations.length > 0 && <p className="mining-extraction-note">
          跳过 {extraction.skipped_conversations.length} 个无完整问答或超长的会话：{extraction.skipped_conversations.map((id) => `#${id}`).join('、')}
        </p>}
        <p className="mining-extraction-batch">批次：{extraction.batch_no}</p>
      </div>}
    </section>

    <section className="kb-section mining-candidates" aria-labelledby="mining-candidates-title">
      <div className="kb-section-heading"><h2 id="mining-candidates-title">候选问答</h2><span className="kb-summary">{data ? `${data.total} 条` : loading ? '加载中…' : '加载失败'}</span></div>
      <p className="kb-description">查看已保存的候选问答，按审核状态筛选。</p>
      {reviewNotice && <p className={`mining-review-notice mining-review-notice--${reviewNotice.kind}`}
        role={reviewNotice.kind === 'success' ? 'status' : 'alert'}>{reviewNotice.message}</p>}
      <div className="mining-tabs" role="group" aria-label="候选状态">
        {STATUS_TABS.map((tab) => <button type="button" aria-controls="mining-candidate-list" aria-pressed={status === tab.value}
          className={status === tab.value ? 'mining-tab--active' : undefined} key={tab.value} onClick={() => { setStatus(tab.value); setOffset(0) }}>
          {tab.label}
        </button>)}
      </div>
      <div role="region" aria-busy={loading} id="mining-candidate-list" aria-label={`${STATUS_TABS.find((tab) => tab.value === status)?.label}候选列表`}>
        {loading ? <p className="kb-empty" role="status">正在加载候选问答…</p>
          : error ? <p className="kb-error" role="alert">{error}</p>
          : !data?.items.length ? <p className="kb-empty" role="status">当前状态下暂无候选问答。</p>
          : <div className="kb-table-scroll">
          <table className="knowledge-files-table mining-table">
            <thead><tr><th scope="col">问题与答案</th><th scope="col">来源会话</th><th scope="col">抽取时间</th><th scope="col">操作</th></tr></thead>
            <tbody>{data.items.map((item) => <tr key={item.id}>
              <td><strong>{item.question}</strong><p>{item.answer}</p></td>
              <td><span className="mining-source">{item.source_ref?.startsWith('conv:') ? `#${item.source_ref.slice(5)}` : item.source_ref || '—'}</span></td>
              <td><time className="mining-time" dateTime={item.created_at}>{new Date(item.created_at).toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false })}</time></td>
              <td><div className="knowledge-file-actions mining-row-actions">
                <button className="kb-button kb-button--small knowledge-view-button" type="button" aria-haspopup="dialog" onClick={() => setSelected(item)} aria-label={`查看 ${item.question}`}>查看</button>
                {item.status === 'kept' && <>
                  <button className="kb-button kb-button--small" type="button" disabled={reviewing} onClick={() => requestReview(item, 'approve')}>采纳</button>
                  <button className="kb-button kb-button--small" type="button" disabled={reviewing} onClick={() => requestReview(item, 'reject')}>弃用</button>
                </>}
              </div></td>
            </tr>)}</tbody>
          </table>
        </div>}
      </div>
      <footer className="mining-list-footer"><span>{data ? `共 ${data.total} 条 · 每页 20 条` : '每页 20 条'}</span><div className="knowledge-file-actions">
        <button className="kb-button kb-button--small" type="button" disabled={!data || offset === 0} onClick={() => setOffset((value) => Math.max(0, value - 20))}>上一页</button>
        <span>{data ? `${offset / 20 + 1} / ${pages}` : '— / —'}</span>
        <button className="kb-button kb-button--small" type="button" disabled={!data || offset + 20 >= data.total} onClick={() => setOffset((value) => value + 20)}>下一页</button>
      </div></footer>
    </section>
    {selected && <MiningCandidateDialog key={selected.id} candidate={selected}
      statusLabel={STATUS_TABS.find((tab) => tab.value === selected.status)?.label || selected.status}
      busy={reviewing} onReview={(action) => requestReview(selected, action)}
      onClose={() => setSelected(null)} />}
    {review && <MiningReviewDialog candidate={review.candidate} action={review.action} busy={reviewing}
      onConfirm={() => void confirmReview()} onClose={() => setReview(null)} />}
  </section>
}
