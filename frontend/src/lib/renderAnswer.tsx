// Render the model's plain-text answer: paragraphs, bullet and numbered lists,
// **bold**, and [n] citations turned into buttons. No HTML from the model is
// ever injected, so a hostile answer cannot run script in the page.

import type { ReactNode } from 'react'

type Cite = (n: number) => void

function inline(text: string, onCite: Cite, known: Set<number>, key: string): ReactNode[] {
  const out: ReactNode[] = []
  const pattern = /(\*\*[^*]+\*\*|\[\d+\])/g
  let last = 0
  let i = 0
  for (const match of text.matchAll(pattern)) {
    const at = match.index ?? 0
    if (at > last) out.push(text.slice(last, at))
    const token = match[0]
    if (token.startsWith('**')) {
      out.push(<strong key={`${key}-b${i++}`}>{token.slice(2, -2)}</strong>)
    } else {
      const n = Number(token.slice(1, -1))
      out.push(
        known.has(n) ? (
          <button key={`${key}-c${i++}`} className="cite" onClick={() => onCite(n)} aria-label={`Show source ${n}`}>
            {n}
          </button>
        ) : (
          token
        ),
      )
    }
    last = at + token.length
  }
  if (last < text.length) out.push(text.slice(last))
  return out
}

export function renderAnswer(text: string, onCite: Cite, sourceNumbers: number[]): ReactNode {
  const known = new Set(sourceNumbers)
  const blocks = text.trim().split(/\n{2,}/)
  return blocks.map((block, b) => {
    const lines = block.split('\n').filter((l) => l.trim())
    const bullet = lines.every((l) => /^\s*[-*•]\s+/.test(l))
    const numbered = lines.every((l) => /^\s*\d+[.)]\s+/.test(l))
    if (lines.length && (bullet || numbered)) {
      const items = lines.map((l, j) => (
        <li key={j}>{inline(l.replace(/^\s*([-*•]|\d+[.)])\s+/, ''), onCite, known, `${b}-${j}`)}</li>
      ))
      return numbered ? <ol key={b}>{items}</ol> : <ul key={b}>{items}</ul>
    }
    return (
      <p key={b}>
        {lines.flatMap((l, j) => (j ? [<br key={`br${j}`} />, ...inline(l, onCite, known, `${b}-${j}`)] : inline(l, onCite, known, `${b}-${j}`)))}
      </p>
    )
  })
}
