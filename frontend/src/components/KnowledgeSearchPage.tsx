import { type FormEvent, useState } from 'react'

import { searchKnowledge } from '../api/knowledge-base'
import type { KnowledgeReference } from '../types/knowledge-base'

const EXAMPLES = ['邮费是多少？', '退货多久能退款？', '会员有什么权益？']

export function KnowledgeSearchPage() {
  const [topK, setTopK] = useState(10)
  const [question, setQuestion] = useState('')
  const [searchedQuestion, setSearchedQuestion] = useState('')
  const [references, setReferences] = useState<KnowledgeReference[]>([])
  const [isSearching, setIsSearching] = useState(false)
  const [error, setError] = useState('')

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const query = question.trim()
    if (!query || isSearching) return
    setIsSearching(true)
    setSearchedQuestion(query)
    setReferences([])
    setError('')
    try {
      const result = await searchKnowledge(query, topK)
      setReferences(result.references)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '知识检索失败，请稍后重试。')
    } finally {
      setIsSearching(false)
    }
  }

  return <section className="search-page" aria-labelledby="search-title">
    <header className="search-heading">
      <div>
        <h1 id="search-title">知识检索</h1>
        <p>输入问题，查看知识库混合召回并精排后的原文块与相关性分数。</p>
      </div>
      <span className="kb-stage">独立检索 · 不生成回答</span>
    </header>

    <div className="search-workbench">
      <aside className="search-settings" aria-labelledby="search-settings-title">
        <div className="search-settings-heading">
          <span className="search-section-icon" aria-hidden="true">⌕</span>
          <div>
            <h2 id="search-settings-title">检索参数</h2>
            <p>控制每次返回的知识块数量</p>
          </div>
        </div>
        <div className="search-setting-block">
          <label htmlFor="search-top-k">最终知识块数量</label>
          <p>精排后最多返回多少个知识块</p>
          <div className="search-top-k-control">
            <input id="search-top-k" type="range" min="1" max="10" value={topK}
              onChange={(event) => setTopK(Number(event.target.value))} />
            <output htmlFor="search-top-k">{topK}</output>
          </div>
        </div>
        <div className="search-setting-block search-setting-block--quiet">
          <span className="search-setting-label">检索方式</span>
          <strong>混合检索 + 精排</strong>
          <p>语义与关键词召回后，按模型相关性精排</p>
        </div>
        <p className="search-settings-note">检索只读取知识库，不修改知识块或向量。</p>
      </aside>

      <section className="search-panel" aria-labelledby="search-results-title">
        <header className="search-panel-header">
          <div>
            <h2 id="search-results-title">检索结果</h2>
            <p>展示已入库知识块的当前原文</p>
          </div>
          {searchedQuestion && !isSearching && !error && <span className="search-panel-status">召回 {references.length} 块</span>}
        </header>

        <div className={`search-panel-body${searchedQuestion ? ' search-panel-body--active' : ''}`} aria-live="polite">
          {!searchedQuestion ? <div className="search-empty-state">
            <div className="search-empty-icon" aria-hidden="true">⌕</div>
            <h3>试着检索一个知识库问题</h3>
            <p>这里直接展示相近的知识块，不调用回答模型。</p>
            <div className="search-examples" aria-label="示例问题">
              {EXAMPLES.map((example) => <button key={example} type="button" onClick={() => setQuestion(example)}>{example}</button>)}
            </div>
          </div> : <>
            <p className="search-query">“{searchedQuestion}” 的检索结果</p>
            {isSearching ? <p className="search-feedback">正在检索知识库…</p>
              : error ? <p className="search-error" role="alert">{error}</p>
              : references.length === 0 ? <p className="search-feedback">没有找到相关知识块。</p>
              : <ol className="search-results">
                {references.map((reference) => <li className="search-result" key={reference.id}>
                  <div className="search-result-heading">
                    <span className="search-result-title">{reference.questions || reference.section_path || reference.category}</span>
                    <span className="search-result-score">精排分数 {reference.score.toFixed(4)}</span>
                  </div>
                  <p className="search-result-source">{reference.source_file || '未标记来源'} · {reference.section_path || reference.category} · ID {reference.id}</p>
                  <details className="search-result-content">
                    <summary>查看原文</summary>
                    <p>{reference.answer}</p>
                  </details>
                </li>)}
              </ol>}
          </>}
        </div>

        <form className="search-form" onSubmit={handleSubmit}>
          <label className="sr-only" htmlFor="search-question">输入检索问题</label>
          <div className="search-form-box">
            <textarea id="search-question" rows={2} value={question} placeholder="输入你想检索的知识库问题…"
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault()
                  event.currentTarget.form?.requestSubmit()
                }
              }} />
            <button type="submit" disabled={isSearching || !question.trim()}>{isSearching ? '检索中' : '检索'}</button>
          </div>
          <p>每次检索独立进行 · Enter 检索 · Shift + Enter 换行</p>
        </form>
      </section>
    </div>
  </section>
}
