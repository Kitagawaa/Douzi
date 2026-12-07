import { useEffect, useState } from 'react'

import { getEvalRuns, getEvalStatus, startEvalRun } from '../api/knowledge-base'
import type { EvalRun } from '../types/knowledge-base'

const METRICS = [
  ['recall_at_5', 'Recall@5'],
  ['recall_at_10', 'Recall@10'],
  ['mrr', 'MRR'],
  ['faithfulness', 'Faithfulness'],
] as const
const dateTime = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'short', timeStyle: 'medium' })
const percent = (score: number) => `${(score * 100).toFixed(1)}%`

export function EvalTrendPage() {
  const [runs, setRuns] = useState<EvalRun[] | null>(null)
  const [loadingError, setLoadingError] = useState('')
  const [error, setError] = useState('')
  const [starting, setStarting] = useState(false)
  const [running, setRunning] = useState(false)
  const [notice, setNotice] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    void getEvalRuns(controller.signal).then(setRuns).catch((error: Error) => {
      if (!controller.signal.aborted) setLoadingError(error.message)
    })
    void getEvalStatus(controller.signal).then((status) => {
      if (!controller.signal.aborted && status === 'running') setRunning(true)
    }).catch((error: Error) => {
      if (!controller.signal.aborted) setError(error.message)
    })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!running) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>

    async function poll() {
      try {
        const status = await getEvalStatus(controller.signal)
        if (controller.signal.aborted) return
        setError('')
        if (status !== 'running') {
          if (status === 'failed' || status === 'idle') {
            setError('本轮评估未完成，请重试。')
            setRunning(false)
            return
          }
          const rows = await getEvalRuns(controller.signal)
          if (!controller.signal.aborted) {
            setRuns(rows)
            setLoadingError('')
            setNotice('评估完成，趋势已更新。')
            setRunning(false)
          }
          return
        }
      } catch (error) {
        if (controller.signal.aborted) return
        setError((error as Error).message)
      }
      timer = setTimeout(() => void poll(), 3000)
    }

    timer = setTimeout(() => void poll(), 3000)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [running])

  async function runEvaluation() {
    setStarting(true)
    setError('')
    setNotice('')
    try {
      await startEvalRun()
      setRunning(true)
    } catch (error) {
      setError((error as Error).message)
    } finally {
      setStarting(false)
    }
  }

  const latest = runs?.at(-1)
  const previous = runs?.at(-2)
  const times = runs?.map((run) => Date.parse(run.created_at)) ?? []
  const firstTime = times[0] ?? 0
  const duration = (times.at(-1) ?? firstTime) - firstTime

  return <div className="knowledge-page">
    <header className="knowledge-heading">
      <h1>评估趋势</h1>
      <button className="kb-button knowledge-view-button" disabled={starting || running}
        onClick={() => void runEvaluation()}>{starting || running ? '评估中…' : '运行评估'}</button>
    </header>
    {error && <p className="kb-error" role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
    {loadingError ? <p className="kb-error" role="alert">{loadingError}</p>
      : !runs ? <p className="kb-empty" role="status">正在加载评估结果…</p>
      : !latest ? <section className="kb-section"><p className="kb-empty">暂无已完成的评估。</p></section>
      : <>
        <section className="eval-trend-grid" aria-label="指标趋势">
          {METRICS.map(([key, label]) => {
            const change = previous ? Math.round((latest.metrics[key] - previous.metrics[key]) * 1000) / 10 : 0
            // 横坐标按实际时间间隔，纵坐标固定为 0 到 100%。
            const points = runs.map((run, index) => ({
              x: duration ? 4 + (times[index] - firstTime) / duration * 312 : 160,
              y: 68 - run.metrics[key] * 64,
            }))
            return <article className="eval-trend-card" key={key}>
              <h2>{label}</h2>
              <div className="eval-trend-value">
                <strong>{percent(latest.metrics[key])}</strong>
                {previous && <span className={change < 0 ? 'eval-trend-down' : change > 0 ? 'eval-trend-up' : ''}>
                  {change === 0 ? '较上轮持平' : `${change > 0 ? '↑' : '↓'} ${Math.abs(change).toFixed(1)} 个百分点`}
                </span>}
              </div>
              <svg className="eval-trend-chart" viewBox="0 0 320 72" preserveAspectRatio="none" aria-hidden="true">
                <path d="M4 4H316 M4 36H316 M4 68H316" stroke="#e8edf3" />
                <polyline points={points.map(({ x, y }) => `${x},${y}`).join(' ')} fill="none"
                  stroke="currentColor" strokeWidth="2" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
                <circle cx={points.at(-1)?.x} cy={points.at(-1)?.y} r="3" fill="currentColor" />
              </svg>
            </article>
          })}
        </section>
        <section className="kb-section" aria-label="评估历史">
          <div className="kb-table-scroll">
            <table className="knowledge-files-table">
              <thead><tr>
                <th scope="col">完成时间</th><th scope="col">触发方式</th><th scope="col">题数</th>
                {METRICS.map(([key, label]) => <th scope="col" key={key}>{label}</th>)}
              </tr></thead>
              <tbody>{runs.toReversed().map((run) => <tr key={run.id}>
                <td><time dateTime={run.created_at}>{dateTime.format(new Date(run.created_at))}</time></td>
                <td>{run.triggered_by}</td><td>{run.dataset_size}</td>
                {METRICS.map(([key]) => <td key={key}>{percent(run.metrics[key])}</td>)}
              </tr>)}</tbody>
            </table>
          </div>
        </section>
      </>}
  </div>
}
