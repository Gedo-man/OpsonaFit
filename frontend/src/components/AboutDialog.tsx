import { useEffect, useRef } from 'react'
import type { About, ModelInfo } from '../api'

interface Props {
  open: boolean
  about: About | null
  models: ModelInfo[]
  onClose: () => void
}

const STEPS = [
  ['Check', 'Greetings get a short reply; emergencies get a safety message. Nothing is searched.'],
  ['Search', 'The question is matched against every passage of both textbooks by meaning (embeddings) and by keywords (BM25), then the best are re-ranked.'],
  ['Decide', 'If even the best passage is not similar enough, the assistant says it cannot answer instead of guessing.'],
  ['Write', 'A language model writes the answer using only those passages and cites each one by number.'],
]

export function AboutDialog({ open, about, models, onClose }: Props) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = ref.current
    if (!d) return
    if (open && !d.open) d.showModal()
    if (!open && d.open) d.close()
  }, [open])

  const ev = about?.retrieval_eval
  return (
    <dialog ref={ref} className="about" onClose={onClose} onClick={(e) => e.target === ref.current && onClose()}>
      <div className="about-body">
        <div className="sources-head">
          <h2>How it works</h2>
          <button className="ghost icon" onClick={onClose} aria-label="Close">
            ✕
          </button>
        </div>
        <ol className="steps">
          {STEPS.map(([t, d]) => (
            <li key={t}>
              <b>{t}</b>
              <span>{d}</span>
            </li>
          ))}
        </ol>

        <h3>What it knows</h3>
        {about ? (
          <ul className="plain">
            {about.sources.map((s) => (
              <li key={s.source_url}>
                <a href={s.source_url} target="_blank" rel="noreferrer">
                  {s.source_title}
                </a>{' '}
                {(s.licenses ?? [{ license: s.license, license_url: s.license_url }]).map((l) => (
                  <span key={l.license}>
                    {' · '}
                    <a href={l.license_url} target="_blank" rel="noreferrer">
                      {l.license}
                    </a>
                  </span>
                ))}
              </li>
            ))}
            <li>{about.chunks} passages indexed</li>
          </ul>
        ) : (
          <p>Loading…</p>
        )}

        {ev && (
          <>
            <h3>How well it finds passages</h3>
            <div className="stat">
              <span className="stat-num">{Math.round(ev.recall_at_k * 100)}%</span>
              <span>
                of {ev.n} test questions had the right passage in the top {ev.k} results (Recall@{ev.k}, {ev.model}).
              </span>
            </div>
          </>
        )}

        <h3>Models</h3>
        <ul className="plain">
          {models.map((m) => (
            <li key={m.id}>
              {m.label} {m.free ? <span className="tag">free, runs on CPU</span> : <span className="tag muted">API key</span>}
            </li>
          ))}
          {!models.length && <li>No model is configured on this server.</li>}
        </ul>
        <p className="fine">General education only. Not a medical device and not for diagnosis, treatment or emergencies.</p>
      </div>
    </dialog>
  )
}
