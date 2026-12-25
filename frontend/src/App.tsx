import { useCallback, useEffect, useRef, useState } from 'react'
import { type About, type HistoryTurn, type ModelInfo, askStream, getAbout, getModels } from './api'
import { AboutDialog } from './components/AboutDialog'
import { ChatsDialog } from './components/ChatsDialog'
import { Composer } from './components/Composer'
import { EmptyState } from './components/EmptyState'
import { Header } from './components/Header'
import { Message, type Turn } from './components/Message'
import { SourcesPanel } from './components/SourcesPanel'
import { type ChatMemory, type SavedChat, deleteChat, loadChats, saveChat } from './lib/chats'
import { loadProfile, loadRemember, saveProfile, saveRemember } from './lib/profile'

type Theme = 'light' | 'dark'

// Always starts in light, whatever the system setting. Only a click on the
// button is remembered. (The old 'theme' key also stored the system setting.)
const THEME_KEY = 'theme-choice'

// The server accepts at most 40 history messages; it keeps the newest that fit
// its token budget and folds older ones into the chat's summary.
const MAX_HISTORY = 40

/** Answered turns as messages, oldest first. */
function messagesOf(turns: Turn[]): HistoryTurn[] {
  return turns
    .filter((t) => t.status === 'done' && t.answer && (t.intent === 'question' || t.intent === 'social') && !t.abstained)
    .flatMap((t) => [
      { role: 'user' as const, content: t.question.slice(0, 1000) },
      { role: 'assistant' as const, content: t.answer.slice(0, 4000) },
    ])
}

function initialTheme(): Theme {
  return localStorage.getItem(THEME_KEY) === 'dark' ? 'dark' : 'light'
}

export default function App() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [chatId, setChatId] = useState<string>(() => crypto.randomUUID())
  const [chats, setChats] = useState<SavedChat[]>(loadChats)
  const [chatsOpen, setChatsOpen] = useState(false)
  const [profile, setProfile] = useState<string>(loadProfile)
  const [remember, setRemember] = useState<boolean>(loadRemember)
  const memoryRef = useRef<ChatMemory>({ summary: '', folded: 0 })
  const profileRef = useRef(profile)
  useEffect(() => {
    profileRef.current = profile
    saveProfile(profile)
  }, [profile])
  const [models, setModels] = useState<ModelInfo[]>([])
  const [model, setModel] = useState<string | null>(null)
  const [about, setAbout] = useState<About | null>(null)
  const [aboutOpen, setAboutOpen] = useState(false)
  const [panel, setPanel] = useState<{ turnId: string; n: number | null } | null>(null)
  const [theme, setTheme] = useState<Theme>(initialTheme)
  const abortRef = useRef<AbortController | null>(null)
  const turnsRef = useRef<Turn[]>([])
  useEffect(() => {
    turnsRef.current = turns
  }, [turns])
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    getModels()
      .then((r) => {
        setModels(r.models)
        setModel(r.default)
      })
      .catch(() => setModels([]))
    getAbout().then(setAbout).catch(() => setAbout(null))
  }, [])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#121211' : '#ffffff')
  }, [theme])

  const toggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark'
    localStorage.setItem(THEME_KEY, next)
    setTheme(next)
  }

  useEffect(() => {
    if (turns.length) endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [turns])

  const update = (id: string, patch: (t: Turn) => Partial<Turn>) =>
    setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...patch(t) } : t)))

  const ask = useCallback(
    async (question: string, replaceId?: string) => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      const id = crypto.randomUUID()
      const fresh: Turn = { id, question, answer: '', sources: [], status: 'waiting' }
      const current = turnsRef.current
      const at = replaceId ? current.findIndex((t) => t.id === replaceId) : -1
      // A retry replaces its turn in place and uses only the turns before it.
      const mem = memoryRef.current
      const history = messagesOf(at >= 0 ? current.slice(0, at) : current)
        .slice(mem.folded)
        .slice(-MAX_HISTORY)
      setTurns((all) => {
        const i = replaceId ? all.findIndex((t) => t.id === replaceId) : -1
        return i >= 0 ? [...all.slice(0, i), fresh, ...all.slice(i + 1)] : [...all, fresh]
      })

      try {
        await askStream(
          {
            question,
            llm_id: model,
            history,
            memory: { summary: mem.summary, profile: remember ? profileRef.current : '' },
            remember,
          },
          (e) => {
            switch (e.type) {
              case 'meta':
                return update(id, () => ({ intent: e.intent }))
              case 'sources':
                setPanel((p) => p ?? (window.innerWidth > 1100 ? { turnId: id, n: null } : null))
                return update(id, () => ({ sources: e.sources }))
              case 'model':
                return update(id, () => ({ model: e.id }))
              case 'token':
                return update(id, (t) => ({ answer: t.answer + e.text, status: 'streaming' }))
              case 'done':
                return update(id, () => ({ answer: e.answer, abstained: e.abstained, status: 'done' }))
              case 'memory':
                memoryRef.current = { summary: e.summary, folded: mem.folded + e.folded }
                if (remember) setProfile(e.profile)
                return
              case 'error':
                return update(id, () => ({ status: 'error', error: e.message }))
            }
          },
          controller.signal,
        )
      } catch (err) {
        if (controller.signal.aborted) {
          update(id, (t) => ({ status: 'done', answer: t.answer || 'Stopped.' }))
        } else {
          update(id, () => ({ status: 'error', error: err instanceof Error ? err.message : String(err) }))
        }
      } finally {
        update(id, (t) => (t.status === 'waiting' || t.status === 'streaming' ? { status: 'done' } : {}))
      }
    },
    [model, remember],
  )

  const busy = turns.some((t) => t.status === 'waiting' || t.status === 'streaming')

  // Save the chat in this browser whenever an answer finishes.
  useEffect(() => {
    if (!busy && turns.length) saveChat(chatId, turns, memoryRef.current)
  }, [busy, turns, chatId])

  const newChat = () => {
    abortRef.current?.abort()
    setTurns([])
    setPanel(null)
    setChatId(crypto.randomUUID())
    memoryRef.current = { summary: '', folded: 0 }
  }

  const openChat = (id: string) => {
    const chat = loadChats().find((c) => c.id === id)
    if (!chat) return
    abortRef.current?.abort()
    setTurns(chat.turns)
    setChatId(chat.id)
    memoryRef.current = chat.memory ?? { summary: '', folded: 0 }
    setPanel(null)
    setChatsOpen(false)
  }

  const removeChat = (id: string) => {
    setChats(deleteChat(id))
    if (id === chatId) newChat()
  }

  const retry = (turnId: string) => {
    const turn = turnsRef.current.find((t) => t.id === turnId)
    if (turn) ask(turn.question, turnId)
  }
  const panelTurn = panel ? turns.find((t) => t.id === panel.turnId) : undefined
  const labelOf = (id?: string) => models.find((m) => m.id === id)?.label

  return (
    <div className={`app ${panelTurn?.sources.length ? 'with-panel' : ''}`}>
      <Header
        models={models}
        model={model}
        onModel={setModel}
        onAbout={() => setAboutOpen(true)}
        onNew={newChat}
        onChats={() => {
          setChats(loadChats())
          setChatsOpen(true)
        }}
        theme={theme}
        onTheme={toggleTheme}
      />
      <main className="main">
        <div className="thread">
          {turns.length === 0 ? (
            <EmptyState onAsk={(q) => ask(q)} />
          ) : (
            turns.map((t) => (
              <Message
                key={t.id}
                turn={t}
                modelLabel={labelOf(t.model)}
                activeSource={panel?.turnId === t.id ? panel.n : null}
                onCite={(turnId, n) => setPanel({ turnId, n })}
                onRetry={retry}
              />
            ))
          )}
          <div ref={endRef} />
        </div>
        {panelTurn && panelTurn.sources.length > 0 && (
          <SourcesPanel sources={panelTurn.sources} active={panel?.n ?? null} onClose={() => setPanel(null)} />
        )}
      </main>
      <Composer busy={busy} onSend={(q) => ask(q)} onStop={() => abortRef.current?.abort()} />
      <ChatsDialog
        open={chatsOpen}
        chats={chats}
        current={chatId}
        onOpen={openChat}
        onDelete={removeChat}
        onNew={() => {
          newChat()
          setChatsOpen(false)
        }}
        profile={profile}
        remember={remember}
        onForget={() => setProfile('')}
        onRemember={(on) => {
          setRemember(on)
          saveRemember(on)
        }}
        onClose={() => setChatsOpen(false)}
      />
      <AboutDialog open={aboutOpen} about={about} models={models} onClose={() => setAboutOpen(false)} />
    </div>
  )
}
