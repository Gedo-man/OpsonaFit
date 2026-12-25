// Render the model's plain-text answer: paragraphs, headings, bullet and
// numbered lists, Markdown tables, **bold**, LaTeX math, and [n] citations
// turned into buttons. No HTML from the model is ever injected: math goes
// through KaTeX with `trust: false`, which escapes text and refuses commands
// such as \href and \htmlId, so a hostile answer cannot run script in the page.

import katex from 'katex'
import type { ReactNode } from 'react'

type Cite = (n: number) => void

function math(tex: string, display: boolean, key: string): ReactNode {
  const html = katex.renderToString(tex, { displayMode: display, throwOnError: false, trust: false, maxSize: 20, maxExpand: 200 })
  return display ? (
    <div key={key} className="math-display" dangerouslySetInnerHTML={{ __html: html }} />
  ) : (
    <span key={key} dangerouslySetInnerHTML={{ __html: html }} />
  )
}

// $$display$$, \[display\], \(inline\), and $inline$. A single $ pair counts as
// math only when no space follows the opening $ or precedes the closing one and
// no digit follows the closing $, so prices like "$5 to $10" stay text.
const MATH = String.raw`\$\$[^$]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<![\\$\w])\$(?=\S)[^$\n]+?(?<=\S)\$(?![\w$])`

function unwrapMath(token: string): { tex: string; display: boolean } {
  if (token.startsWith('$$')) return { tex: token.slice(2, -2), display: true }
  if (token.startsWith('\\[')) return { tex: token.slice(2, -2), display: true }
  if (token.startsWith('\\(')) return { tex: token.slice(2, -2), display: false }
  return { tex: token.slice(1, -1), display: false }
}

function inline(text: string, onCite: Cite, known: Set<number>, key: string): ReactNode[] {
  const out: ReactNode[] = []
  const pattern = new RegExp(`(${MATH}|\\*\\*[^*]+\\*\\*|\\[\\d+\\])`, 'g')
  let last = 0
  let i = 0
  for (const match of text.matchAll(pattern)) {
    const at = match.index ?? 0
    if (at > last) out.push(text.slice(last, at))
    const token = match[0]
    if (token.startsWith('$') || token.startsWith('\\[') || token.startsWith('\\(')) {
      const { tex, display } = unwrapMath(token)
      out.push(math(tex, display, `${key}-m${i++}`))
    } else if (token.startsWith('**')) {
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

const isTableRow = (line: string) => /^\s*\|.*\|\s*$/.test(line)
const isTableRule = (line: string) => /^\s*\|?(\s*:?-{2,}:?\s*\|)+\s*:?-*:?\s*\|?\s*$/.test(line)

function cells(line: string): string[] {
  return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim())
}

/** Split a block's lines into runs of table rows and runs of other lines. */
function segments(lines: string[]): { table: boolean; lines: string[] }[] {
  const out: { table: boolean; lines: string[] }[] = []
  for (const line of lines) {
    const table = isTableRow(line)
    const last = out[out.length - 1]
    if (last && last.table === table) last.lines.push(line)
    else out.push({ table, lines: [line] })
  }
  return out
}

function table(lines: string[], onCite: Cite, known: Set<number>, key: string): ReactNode {
  const hasHead = lines.length > 1 && isTableRule(lines[1])
  const head = hasHead ? cells(lines[0]) : null
  const body = (hasHead ? lines.slice(2) : lines).filter((l) => !isTableRule(l)).map(cells)
  return (
    <div className="table-wrap" key={key}>
      <table>
        {head && (
          <thead>
            <tr>
              {head.map((c, i) => (
                <th key={i}>{inline(c, onCite, known, `${key}-h${i}`)}</th>
              ))}
            </tr>
          </thead>
        )}
        <tbody>
          {body.map((row, r) => (
            <tr key={r}>
              {row.map((c, i) => (
                <td key={i}>{inline(c, onCite, known, `${key}-${r}-${i}`)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function textBlock(lines: string[], onCite: Cite, known: Set<number>, key: string): ReactNode {
  const joined = lines.join('\n').trim()
  const block = /^\$\$([\s\S]+)\$\$$/.exec(joined) ?? /^\\\[([\s\S]+)\\\]$/.exec(joined)
  if (block && !block[1].includes('$$')) return math(block[1], true, key)
  const heading = lines.length === 1 && /^\s*#{1,6}\s+/.test(lines[0])
  if (heading) return <h3 key={key}>{inline(lines[0].replace(/^\s*#{1,6}\s+/, ''), onCite, known, key)}</h3>
  const bullet = lines.every((l) => /^\s*[-*•]\s+/.test(l))
  const numbered = lines.every((l) => /^\s*\d+[.)]\s+/.test(l))
  if (lines.length && (bullet || numbered)) {
    const items = lines.map((l, j) => (
      <li key={j}>{inline(l.replace(/^\s*([-*•]|\d+[.)])\s+/, ''), onCite, known, `${key}-${j}`)}</li>
    ))
    return numbered ? <ol key={key}>{items}</ol> : <ul key={key}>{items}</ul>
  }
  return (
    <p key={key}>
      {lines.flatMap((l, j) => {
        const text = inline(l.replace(/^\s*#{1,6}\s+/, ''), onCite, known, `${key}-${j}`)
        return j ? [<br key={`br${j}`} />, ...text] : text
      })}
    </p>
  )
}

export function renderAnswer(text: string, onCite: Cite, sourceNumbers: number[]): ReactNode {
  const known = new Set(sourceNumbers)
  const blocks = text.trim().split(/\n{2,}/)
  return blocks.flatMap((block, b) => {
    const lines = block.split('\n').filter((l) => l.trim())
    return segments(lines).map((seg, s) =>
      seg.table ? table(seg.lines, onCite, known, `${b}-${s}`) : textBlock(seg.lines, onCite, known, `${b}-${s}`),
    )
  })
}
