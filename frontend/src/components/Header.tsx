import type { ModelInfo } from '../api'
import { Logo } from './Logo'

interface Props {
  models: ModelInfo[]
  model: string | null
  onModel: (id: string) => void
  onAbout: () => void
  onNew: () => void
  theme: 'light' | 'dark'
  onTheme: () => void
}

export function Header({ models, model, onModel, onAbout, onNew, theme, onTheme }: Props) {
  return (
    <header className="header">
      <button className="brand" onClick={onNew} aria-label="Start a new conversation">
        <Logo />
        <span className="brand-text">
          <span className="brand-name">Nutrition RAQA</span>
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
