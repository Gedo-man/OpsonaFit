import { useState } from 'react'
import type { Intent, Source } from '../api'
import { renderAnswer } from '../lib/renderAnswer'

export interface Turn {
  id: string
  question: string
  answer: string
  sources: Source[]
  intent?: Intent
  model?: string
  status: 'waiting' | 'streaming' | 'done' | 'error'
  abstained?: boolean
  error?: string
}

interface Props {
  turn: Turn
  modelLabel?: string
  activeSource: number | null
  onCite: (turnId: string, n: number) => void
  onRetry: (turnId: string) => void
}

export function Message({ turn, modelLabel, activeSource, onCite, onRetry }: Props) {
  const nums = turn.sources.map((s) => s.n)
  const notice =
    turn.intent === 'crisis' || turn.intent === 'unsafe'
      ? 'crisis'
      : turn.intent === 'off_topic' || turn.intent === 'injection' || turn.abstained
        ? 'abstain'
        : null
  const title =
    turn.intent === 'crisis'
      ? 'Please get help now'
      : turn.intent === 'unsafe'
        ? 'I can’t help with that'
        : turn.intent === 'off_topic'
          ? 'Outside fitness and nutrition'
          : turn.intent === 'injection'
            ? 'I can’t do that'
            : 'Not in the textbooks'
  const [copied, setCopied] = useState(false)

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(turn.answer)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      setCopied(false)
    }
  }

  return (
    <article className="turn">
      <div className="question">{turn.question}</div>
      <div className={`answer ${notice ? `notice ${notice}` : ''}`} aria-busy={turn.status !== 'done'}>
        {turn.status === 'waiting' && (
          <div className="thinking">
            <span className="dots" aria-hidden="true">
              <i />
              <i />
              <i />
            </span>
            {turn.sources.length ? `Found ${turn.sources.length} passages. Writing the answer…` : 'Searching the textbooks…'}
          </div>
        )}
        {notice && <div className="notice-title">{title}</div>}
        {turn.answer && <div className="prose">{renderAnswer(turn.answer, (n) => onCite(turn.id, n), nums)}</div>}
        {turn.status === 'streaming' && <span className="caret" aria-hidden="true" />}
        {turn.status === 'error' && (
          <div className="error-row">
            <span>{turn.error}</span>
            <button className="ghost" onClick={() => onRetry(turn.id)}>
              Try again
            </button>
          </div>
        )}
        {turn.sources.length > 0 && (
          <div className="source-chips" aria-label="Sources">
            {turn.sources.map((s) => (
              <button
                key={s.n}
                className={`chip ${activeSource === s.n ? 'active' : ''}`}
                onClick={() => onCite(turn.id, s.n)}
                title={s.title || s.source_title}
              >
                <b>{s.n}</b> <span>{s.title || s.source_title}</span>
              </button>
            ))}
          </div>
        )}
        {turn.status === 'done' && (
          <div className="turn-foot">
            {modelLabel && <span className="meta">Written by {modelLabel}</span>}
            {turn.answer && (
              <span className="turn-actions">
                <button className="ghost small" onClick={copy}>
                  {copied ? 'Copied' : 'Copy'}
                </button>
                <button className="ghost small" onClick={() => onRetry(turn.id)}>
                  Retry
                </button>
              </span>
            )}
          </div>
        )}
      </div>
    </article>
  )
}
