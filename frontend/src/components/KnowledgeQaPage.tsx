import { type FormEvent, useEffect, useRef, useState } from 'react'

import { askKnowledge } from '../api/knowledge-base'
import type { KnowledgeAnswer } from '../types/knowledge-base'
import { MessageContent } from './MessageContent'

const EXAMPLE_QUESTIONS = ['邮费是多少？', '退货多久能退款？', '会员有什么权益？']
type QaTurn = { id: string; question: string; result?: KnowledgeAnswer; error?: string }

export function KnowledgeQaPage() {
  const [topK, setTopK] = useState(5)
  const [question, setQuestion] = useState('')
  const [turns, setTurns] = useState<QaTurn[]>([])
  const [isSending, setIsSending] = useState(false)
  const bodyRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const body = bodyRef.current
    if (body) body.scrollTop = body.scrollHeight
  }, [turns.length])

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const text = question.trim()
    if (!text || isSending) return

    const id = crypto.randomUUID()
    setTurns((current) => [...current, { id, question: text }])
    setQuestion('')
    setIsSending(true)
    try {
      const result = await askKnowledge(text, topK)
      setTurns((current) => current.map((turn) => turn.id === id ? { ...turn, result } : turn))
    } catch (error) {
      const message = error instanceof Error ? error.message : '知识问答失败，请稍后重试。'
      setTurns((current) => current.map((turn) => turn.id === id ? { ...turn, error: message } : turn))
    } finally {
      setIsSending(false)
    }
  }

  return (
    <section className="qa-page" aria-labelledby="qa-title">
      <header className="qa-heading">
        <div>
          <h1 id="qa-title">知识问答</h1>
          <p>基于知识库资料提问，查看回答与召回依据。</p>
        </div>
        <span className="qa-stage">知识库测试</span>
      </header>

      <div className="qa-workbench">
        <aside className="qa-settings" aria-labelledby="qa-settings-title">
          <div className="qa-settings-heading">
            <span className="qa-section-icon" aria-hidden="true">✦</span>
            <div>
              <h2 id="qa-settings-title">检索参数</h2>
              <p>控制每次提问选取的知识范围</p>
            </div>
          </div>
          <div className="qa-setting-block">
            <label htmlFor="qa-top-k">召回知识块数量</label>
            <p>按相似度最多取回多少个知识块</p>
            <div className="qa-top-k-control">
              <input id="qa-top-k" type="range" min="1" max="10" value={topK}
                onChange={(event) => setTopK(Number(event.target.value))} />
              <output htmlFor="qa-top-k">{topK}</output>
            </div>
          </div>
          <div className="qa-setting-block qa-setting-block--quiet">
            <span className="qa-setting-label">检索方式</span>
            <strong>Dense 向量检索</strong>
            <p>使用当前知识库的语义向量</p>
          </div>
          <p className="qa-settings-note">参数仅用于知识问答测试，不影响客服聊天。</p>
        </aside>

        <section className="qa-conversation" aria-labelledby="qa-conversation-title">
          <header className="qa-conversation-header">
            <div>
              <h2 id="qa-conversation-title">问答测试</h2>
              <p>回答附带参考知识与召回分数</p>
            </div>
            <span className="qa-conversation-status">测试模式</span>
          </header>

          <div className={`qa-conversation-body${turns.length ? ' qa-conversation-body--active' : ''}`} ref={bodyRef} aria-live="polite">
            {turns.length === 0 ? <div className="qa-empty-state">
              <div className="qa-empty-icon" aria-hidden="true">
                <svg viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M5 7h22v16H12l-7 5V7Z M10 13h12 M10 18h8" />
                </svg>
              </div>
              <h3>试着问一个知识库问题</h3>
              <p>在这里测试知识库回答，并查看对应的召回详情。</p>
              <div className="qa-examples" aria-label="示例问题">
                {EXAMPLE_QUESTIONS.map((example) => (
                  <button key={example} type="button" onClick={() => setQuestion(example)}>{example}</button>
                ))}
              </div>
            </div> : turns.map((turn) => (
              <div className="qa-turn" key={turn.id}>
                <div className="qa-question-bubble">{turn.question}</div>
                <article className="qa-answer-card">
                  {turn.error ? <p className="qa-answer-error">{turn.error}</p> : turn.result ? <>
                    <div className="message-body qa-answer-text"><MessageContent content={turn.result.answer} /></div>
                    <div className="qa-references">
                      <strong>召回详情 · {turn.result.references.length} 块</strong>
                      {turn.result.references.map((reference, index) => (
                        <details className="qa-reference" key={reference.id}>
                          <summary>
                            <span className="qa-reference-rank">#{index + 1}</span>
                            <span className="qa-reference-title">{reference.questions || reference.section_path || reference.category}</span>
                            <span className="qa-reference-score">{reference.score.toFixed(4)}</span>
                          </summary>
                          <div className="qa-reference-detail">
                            <p>{reference.source_file || '未标记来源'} · {reference.section_path || reference.category} · ID {reference.id}</p>
                            <div>{reference.answer}</div>
                          </div>
                        </details>
                      ))}
                    </div>
                  </> : <p className="qa-answer-loading">正在查找知识并生成回答…</p>}
                </article>
              </div>
            ))}
          </div>

          <form className="qa-composer" onSubmit={handleSubmit}>
            <label className="sr-only" htmlFor="qa-question">输入知识库问题</label>
            <div className="qa-composer-box">
              <textarea id="qa-question" rows={2} value={question} placeholder="输入你想测试的知识库问题…"
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault()
                    event.currentTarget.form?.requestSubmit()
                  }
                }} />
              <button type="submit" disabled={isSending || !question.trim()}>{isSending ? '生成中' : '发送'}</button>
            </div>
            <p>每次提问独立检索 · Enter 发送 · Shift + Enter 换行</p>
          </form>
        </section>
      </div>
    </section>
  )
}
