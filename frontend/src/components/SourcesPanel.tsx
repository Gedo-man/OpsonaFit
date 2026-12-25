import { useEffect, useRef } from 'react'
import type { Source } from '../api'

interface Props {
  sources: Source[]
  active: number | null
  onClose: () => void
}

export function SourcesPanel({ sources, active, onClose }: Props) {
  const refs = useRef<Record<number, HTMLElement | null>>({})

  useEffect(() => {
    if (active != null) refs.current[active]?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }, [active])

  return (
    <aside className="sources" aria-label="Sources for this answer">
      <div className="sources-head">
        <h2>Sources</h2>
        <button className="ghost icon" onClick={onClose} aria-label="Close sources">
          ✕
        </button>
      </div>
      <ol>
        {sources.map((s) => (
          <li key={s.n} ref={(el) => void (refs.current[s.n] = el)} className={active === s.n ? 'active' : ''}>
            <div className="source-top">
              <span className="num">{s.n}</span>
              <span className="source-title">{s.title || 'Passage'}</span>
              {s.match === 'keyword' ? (
                <span className="match-word" title="Found by its words (BM25), so it has no meaning score">
                  Keyword match
                </span>
              ) : (
                <span
                  className="match"
                  title={`How closely this passage matches the question: ${Math.round(s.score * 100)}% (cosine similarity)`}
                >
                  <span style={{ width: `${Math.max(0, Math.min(1, s.score)) * 100}%` }} />
                </span>
              )}
            </div>
            <p className="excerpt">{s.text}</p>
            <div className="source-foot">
              {s.source_url ? (
                <a href={s.source_url} target="_blank" rel="noreferrer">
                  {s.source_title || 'Open source'}
                </a>
              ) : (
                <span>{s.source_title}</span>
              )}
              {s.license &&
                (s.license_url ? (
                  <a href={s.license_url} target="_blank" rel="noreferrer" className="license">
                    {s.license}
                  </a>
                ) : (
                  <span className="license">{s.license}</span>
                ))}
            </div>
          </li>
        ))}
      </ol>
    </aside>
  )
}
