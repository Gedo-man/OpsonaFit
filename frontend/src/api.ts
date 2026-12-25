// Typed client for the FastAPI backend.

export interface Source {
  n: number
  id: string
  title: string
  source_title: string
  source_url: string
  license: string
  license_url: string
  text: string
  score: number
  match?: 'meaning' | 'keyword'
}

export interface ModelInfo {
  id: string
  label: string
  free: boolean
}

export interface About {
  chunks: number
  sources: {
    source_title: string
    source_url: string
    license: string
    license_url: string
    licenses?: { license: string; license_url: string }[]
  }[]
  retrieval_eval: { k: number; n: number; recall_at_k: number; model: string } | null
}

export type Intent = 'question' | 'social' | 'crisis' | 'off_topic' | 'unsafe' | 'injection'

export type StreamEvent =
  | { type: 'meta'; intent: Intent; crisis?: string; routed_by?: string }
  | { type: 'sources'; sources: Source[] }
  | { type: 'model'; id: string }
  | { type: 'token'; text: string }
  | { type: 'done'; answer: string; abstained: boolean }
  | { type: 'memory'; summary: string; profile: string; folded: number }
  | { type: 'error'; message: string }

export async function getModels(): Promise<{ models: ModelInfo[]; default: string | null }> {
  const res = await fetch('/api/models')
  if (!res.ok) throw new Error(`models: HTTP ${res.status}`)
  return res.json()
}

export async function getAbout(): Promise<About> {
  const res = await fetch('/api/about')
  if (!res.ok) throw new Error(`about: HTTP ${res.status}`)
  return res.json()
}

export interface HistoryTurn {
  role: 'user' | 'assistant'
  content: string
}

/** POST a question and call `onEvent` for every Server-Sent Event as it arrives. */
export async function askStream(
  body: {
    question: string
    llm_id?: string | null
    history?: HistoryTurn[]
    memory?: { summary: string; profile: string }
    remember?: boolean
  },
  onEvent: (e: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch('/api/ask/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (res.status === 429) throw new Error('Too many questions in a short time. Wait a minute and try again.')
  if (!res.ok || !res.body) throw new Error(`The server returned HTTP ${res.status}.`)

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    // Events are separated by a blank line; keep any partial event in the buffer.
    let cut: number
    while ((cut = buffer.indexOf('\n\n')) !== -1) {
      const block = buffer.slice(0, cut)
      buffer = buffer.slice(cut + 2)
      const data = block
        .split('\n')
        .filter((line) => line.startsWith('data: '))
        .map((line) => line.slice(6))
        .join('\n')
      if (data) onEvent(JSON.parse(data) as StreamEvent)
    }
  }
}
