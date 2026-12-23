import { useEffect, useRef, useState } from 'react'
import { GITHUB, WEBSITE } from '../links'

interface Props {
  busy: boolean
  onSend: (q: string) => void
  onStop: () => void
}

export function Composer({ busy, onSend, onStop }: Props) {
  const [text, setText] = useState('')
  const ref = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`
  }, [text])

  const submit = () => {
    const q = text.trim()
    if (!q || busy) return
    onSend(q)
    setText('')
  }

  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault()
        submit()
      }}
    >
      <div className="composer-box">
        <label htmlFor="q" className="sr-only">
          Your question
        </label>
        <textarea
          id="q"
          ref={ref}
          rows={1}
          maxLength={1000}
          placeholder="Ask about protein, hydration, vitamins, meals, training…"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
        />
        {busy ? (
          <button type="button" className="send stop" onClick={onStop} aria-label="Stop answering">
            ■
          </button>
        ) : (
          <button type="submit" className="send" disabled={!text.trim()} aria-label="Send question">
            ↑
          </button>
        )}
      </div>
      <p className="fine">
        General education only. Not medical advice, diagnosis or treatment.{' '}
        <span className="fine-links">
          <a href={WEBSITE} target="_blank" rel="noreferrer">Project website</a> ·{' '}
          <a href={GITHUB} target="_blank" rel="noreferrer">GitHub</a>
        </span>
      </p>
    </form>
  )
}
