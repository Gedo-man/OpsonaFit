import { useEffect, useRef } from 'react'
import type { SavedChat } from '../lib/chats'

interface Props {
  open: boolean
  chats: SavedChat[]
  current: string
  onOpen: (id: string) => void
  onDelete: (id: string) => void
  onNew: () => void
  profile: string
  remember: boolean
  onForget: () => void
  onRemember: (on: boolean) => void
  onClose: () => void
}

export function ChatsDialog({ open, chats, current, onOpen, onDelete, onNew, profile, remember, onForget, onRemember, onClose }: Props) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = ref.current
    if (!d) return
    if (open && !d.open) d.showModal()
    if (!open && d.open) d.close()
  }, [open])

  return (
    <dialog ref={ref} className="about chats" onClose={onClose} onClick={(e) => e.target === ref.current && onClose()}>
      <div className="about-body">
        <div className="sources-head">
          <h2>Saved chats</h2>
          <button className="ghost icon" onClick={onClose} aria-label="Close saved chats">
            ✕
          </button>
        </div>
        <h3>What OpsonaFit remembers about you</h3>
        <label className="remember">
          <input type="checkbox" checked={remember} onChange={(e) => onRemember(e.target.checked)} /> Remember facts I
          share, such as my goal, diet or allergies
        </label>
        {profile ? (
          <>
            <pre className="profile">{profile}</pre>
            <button className="ghost chat-new" onClick={onForget}>
              Forget all
            </button>
          </>
        ) : (
          <p className="chat-note">Nothing yet.</p>
        )}
        <h3>Chats</h3>
        <p className="chat-note">Chats and memory are saved in this browser only. Nothing is stored on the server.</p>
        <button className="ghost chat-new" onClick={onNew}>
          + New chat
        </button>
        {chats.length === 0 ? (
          <p className="chat-note">No saved chats yet.</p>
        ) : (
          <ul className="chat-list">
            {chats.map((c) => (
              <li key={c.id} className={c.id === current ? 'active' : ''}>
                <button className="chat-open" onClick={() => onOpen(c.id)}>
                  <span className="chat-title">{c.title}</span>
                  <span className="chat-date">{new Date(c.updated).toLocaleString()}</span>
                </button>
                <button className="ghost" onClick={() => onDelete(c.id)} aria-label={`Delete chat: ${c.title}`}>
                  Delete
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </dialog>
  )
}
