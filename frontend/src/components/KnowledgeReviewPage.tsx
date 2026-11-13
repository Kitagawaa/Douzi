import { Fragment, useEffect, useState } from 'react'

type ReviewItem = {
  id: number
  question: string
  ai_suggested_answer: string | null
  occurrence_count: number
  review_status: '待审' | '通过' | '驳回'
}

type ReviewDetail = ReviewItem & {
  approved_answer: string | null
  originals: {
    id: number
    raw_question: string
    source: string
    retrieved_chunks: { question?: string; answer?: string; source_file?: string; score?: number }[] | null
  }[]
}

const endpoint = '/api/kb/reviews'
const sources: Record<string, string> = {
  retrieval_low_conf: '检索置信度不足',
  self_check: '回答自检',
  user_feedback: '用户点踩',
}

async function request(path: string, options?: RequestInit) {
  const response = await fetch(endpoint + path, options)
  if (!response.ok) {
    const error = await response.json().catch(() => null)
    throw new Error(typeof error?.detail === 'string' ? error.detail : '操作失败，请刷新后重试。')
  }
  return response
}

export function KnowledgeReviewPage() {
  const [items, setItems] = useState<ReviewItem[]>([])
  const [pending, setPending] = useState<number | null>(null)
  const [offset, setOffset] = useState(0)
  const [detail, setDetail] = useState<ReviewDetail | null>(null)
  const [answer, setAnswer] = useState('')
  const [revision, setRevision] = useState(0)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [processing, setProcessing] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    const options = { signal: controller.signal }
    void Promise.all([
      request('', options).then((response) => response.json()),
      request('/pending-count', options).then((response) => response.json()),
    ]).then(([rows, count]) => {
      if (!controller.signal.aborted) {
        setItems(rows)
        setPending(count.pending)
        setOffset((current) => current < count.pending ? current : 0)
      }
    }).catch((error: Error) => {
      if (!controller.signal.aborted) {
        setPending(null)
        setError(error.message)
      }
    }).finally(() => {
      if (!controller.signal.aborted) setLoading(false)
    })
    return () => controller.abort()
  }, [revision])

  function refresh() {
    setDetail(null)
    setLoading(true)
    setRevision((value) => value + 1)
  }

  async function processQuestions() {
    setError('')
    setNotice('')
    setProcessing(true)
    try {
      const { created, merged, skipped } = await (await request(`/process?offset=${offset}`, { method: 'POST' })).json()
      // 成功项会从待整理列表移除，下次只需越过本批失败项。
      setOffset(offset + skipped)
      const retry = skipped ? `，${skipped} 条待重试` : ''
      setNotice(`新增 ${created} 条，合并 ${merged} 条${retry}。`)
    } catch (error) {
      setError((error as Error).message)
    } finally {
      refresh()
      setProcessing(false)
    }
  }

  async function open(id: number) {
    setError('')
    setNotice('')
    setBusy(true)
    try {
      const data: ReviewDetail = await (await request(`/${id}`)).json()
      setDetail(data)
      setAnswer(data.ai_suggested_answer ?? '')
    } catch (error) {
      setError((error as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function review(action: 'approve' | 'reject') {
    if (!detail || busy) return
    setError('')
    setNotice('')
    setBusy(true)
    try {
      const response = await request(`/${detail.id}/${action}`, {
        method: 'POST',
        ...(action === 'approve' && { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ answer }) }),
      })
      const approved = action === 'approve'
      const result = approved ? await response.json() : null
      const status = approved ? '通过' : '驳回'
      setDetail({ ...detail, review_status: status, approved_answer: approved ? answer.trim() : null })
      setItems((rows) => rows.map((row) => row.id === detail.id ? { ...row, review_status: status } : row))
      setNotice(approved ? result.warning ?? '已通过，答案已可检索。' : '已驳回。')
    } catch (error) {
      setError((error as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return <div className="knowledge-page">
    <header className="knowledge-heading">
      <div>
        <h1>知识审核</h1>
        {pending !== null && <p>待整理 {pending} 条</p>}
      </div>
      <div className="knowledge-heading-actions">
        <button className="kb-button" disabled={loading || busy || processing || !pending}
          onClick={() => void processQuestions()}>{processing ? '正在整理…' : '整理问题池'}</button>
        <button className="kb-button" disabled={loading || busy || processing} onClick={() => {
          setError('')
          setNotice('')
          setOffset(0)
          refresh()
        }}>刷新</button>
      </div>
    </header>
    <section className="kb-section" aria-label="审核队列" aria-busy={loading || busy || processing}>
      {error && <p className="kb-error" role="alert">{error}</p>}
      {notice && <p role="status">{notice}</p>}
      {loading ? <p className="kb-empty">正在加载…</p>
        : !items.length ? !error && <p className="kb-empty">暂无审核记录。</p>
          : <div className="kb-table-scroll">
            <table className="knowledge-files-table review-table">
              <thead><tr><th>标准问题与示例答案</th><th>出现次数</th><th>状态</th><th>操作</th></tr></thead>
              <tbody>{items.map((item) => <Fragment key={item.id}>
                <tr>
                  <td><strong>{item.question}</strong>{item.ai_suggested_answer &&
                    <p className="knowledge-file-caption">{item.ai_suggested_answer}</p>}</td>
                  <td>{item.occurrence_count}</td><td><span className="kb-type">{item.review_status}</span></td>
                  <td><button className="kb-button kb-button--small" disabled={busy || processing}
                    aria-expanded={detail?.id === item.id}
                    onClick={() => detail?.id === item.id ? setDetail(null) : void open(item.id)}>
                    {detail?.id === item.id ? '收起' : '查看'}
                  </button></td>
                </tr>
                {detail?.id === item.id && <tr><td colSpan={4} className="review-detail">
                  <h2>用户原话与召回片段</h2>
                  {detail.originals.map((original) => <article key={original.id} className="review-original">
                    <strong>{original.raw_question}</strong>
                    <p className="knowledge-file-caption">{sources[original.source] ?? original.source}</p>
                    {original.retrieved_chunks?.length ? <ul>{original.retrieved_chunks.map((chunk, index) =>
                      <li key={index}>{chunk.question && <strong>{chunk.question}</strong>}
                        <div>{chunk.answer}</div>
                        {(chunk.source_file || chunk.score != null) && <p className="knowledge-file-caption">
                          {[chunk.source_file, chunk.score == null ? null : `相关度 ${chunk.score.toFixed(3)}`].filter(Boolean).join(' · ')}
                        </p>}
                      </li>
                    )}</ul> : <p className="knowledge-file-caption">
                      {original.retrieved_chunks === null ? '未保存召回片段。' : '当轮未召回片段。'}
                    </p>}
                  </article>)}
                  {!detail.originals.length && <p className="kb-empty">暂无关联原话。</p>}
                  {detail.review_status === '待审' ? <>
                    <label className="review-answer">核准答案
                      <textarea value={answer} disabled={busy || processing} rows={4} onChange={(event) => setAnswer(event.target.value)} />
                    </label>
                    <div className="knowledge-file-actions">
                      <button className="kb-button knowledge-view-button" disabled={busy || processing || !answer.trim()}
                        onClick={() => void review('approve')}>通过并入库</button>
                      <button className="kb-button" disabled={busy || processing} onClick={() => void review('reject')}>驳回</button>
                    </div>
                  </> : detail.approved_answer && <p><strong>核准答案</strong><br />{detail.approved_answer}</p>}
                </td></tr>}
              </Fragment>)}</tbody>
            </table>
          </div>}
    </section>
  </div>
}
