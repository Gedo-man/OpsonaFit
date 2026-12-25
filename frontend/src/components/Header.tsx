import type { ModelInfo } from '../api'
import { GITHUB, WEBSITE } from '../links'
import { Logo } from './Logo'

interface Props {
  models: ModelInfo[]
  model: string | null
  onModel: (id: string) => void
  onAbout: () => void
  onNew: () => void
  onChats: () => void
  theme: 'light' | 'dark'
  onTheme: () => void
}

export function Header({ models, model, onModel, onAbout, onNew, onChats, theme, onTheme }: Props) {
  return (
    <header className="header">
      <button className="brand" onClick={onNew} aria-label="Start a new conversation">
        <Logo />
        <span className="brand-text">
          <span className="brand-name">OpsonaFit</span>
          <span className="brand-tag">Cited answers from an open textbook</span>
        </span>
      </button>
      <div className="header-actions">
        {models.length > 0 && (
          <label className="model-select">
            <span className="sr-only">Model</span>
            <select value={model ?? ''} onChange={(e) => onModel(e.target.value)}>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                  {m.free ? '' : ' · API key'}
                </option>
              ))}
            </select>
          </label>
        )}
        <a className="ghost website" href={WEBSITE} target="_blank" rel="noreferrer">
          Project website
        </a>
        <a className="ghost website" href={GITHUB} target="_blank" rel="noreferrer">
          GitHub
        </a>
        <button className="ghost new-chat" onClick={onNew}>
          New chat
        </button>
        <button className="ghost" onClick={onChats}>
          Chats
        </button>
        <button className="ghost" onClick={onAbout}>
          About
        </button>
        <button className="ghost icon" onClick={onTheme} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
          {theme === 'dark' ? '☀' : '☾'}
        </button>
      </div>
    </header>
  )
}
