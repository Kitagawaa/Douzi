import { useState } from 'react'
import type { ChatMessage } from '../types/chat'

export function AnswerFeedback({ value, canDislike, onSelect }: {
  value: ChatMessage['feedback']
  canDislike: boolean
  onSelect: (value: 'up' | 'down') => Promise<void>
}) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')

  async function select(feedback: 'up' | 'down') {
    setPending(true)
    setError('')
    try {
      await onSelect(feedback)
    } catch {
      setError('反馈提交失败，请重试。')
    } finally {
      setPending(false)
    }
  }

  return <div className="answer-feedback" role="group" aria-label="回答满意度">
    <button type="button" aria-label="满意" aria-pressed={value === 'up'} disabled={pending || !!value}
      className={`feedback-button${value === 'up' ? ' feedback-button--selected' : ''}`}
      onClick={() => void select('up')}>👍</button>
    <button type="button" aria-label="不满意" aria-pressed={value === 'down'} disabled={pending || !!value || !canDislike}
      className={`feedback-button${value === 'down' ? ' feedback-button--selected' : ''}`}
      onClick={() => void select('down')}>👎</button>
    {value && <span className="feedback-status" role="status">已反馈</span>}
    {error && <span className="feedback-status" role="alert">{error}</span>}
  </div>
}
