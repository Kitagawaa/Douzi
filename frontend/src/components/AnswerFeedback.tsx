import type { ChatMessage } from '../types/chat'

export function AnswerFeedback({ value, onSelect }: {
  value: ChatMessage['feedback']
  onSelect: (value: 'up' | 'down') => void
}) {
  return <div className="answer-feedback" role="group" aria-label="回答满意度">
    <button type="button" aria-label="满意" aria-pressed={value === 'up'} disabled={!!value}
      className={`feedback-button${value === 'up' ? ' feedback-button--selected' : ''}`}
      onClick={() => onSelect('up')}>👍</button>
    <button type="button" aria-label="不满意" aria-pressed={value === 'down'} disabled={!!value}
      className={`feedback-button${value === 'down' ? ' feedback-button--selected' : ''}`}
      onClick={() => onSelect('down')}>👎</button>
    {value && <span className="feedback-status" role="status">已反馈</span>}
  </div>
}
