// Chats are saved in this browser only (localStorage); nothing is sent to a server.

import type { Turn } from '../components/Message'

/** What the server has summarised: the summary text and how many history messages it covers. */
export interface ChatMemory {
  summary: string
  folded: number
}

export interface SavedChat {
  id: string
  title: string
  updated: number
  turns: Turn[]
  memory?: ChatMemory
}

const KEY = 'opsonafit-chats'
const MAX_CHATS = 30

export function loadChats(): SavedChat[] {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? '[]')
    return Array.isArray(raw) ? (raw as SavedChat[]) : []
  } catch {
    return []
  }
}

function write(chats: SavedChat[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(chats.slice(0, MAX_CHATS)))
  } catch {
    // Storage full or blocked: the chat stays on screen but is not saved.
  }
}

/** Save finished turns of a chat, newest chat first. Unfinished turns are left out. */
export function saveChat(id: string, turns: Turn[], memory?: ChatMemory): SavedChat[] {
  const done = turns.filter((t) => t.status === 'done' || t.status === 'error')
  const others = loadChats().filter((c) => c.id !== id)
  if (!done.length) {
    write(others)
    return others
  }
  const chat = { id, title: done[0].question.slice(0, 80), updated: Date.now(), turns: done, memory }
  const all = [chat, ...others]
  write(all)
  return all
}

export function deleteChat(id: string): SavedChat[] {
  const rest = loadChats().filter((c) => c.id !== id)
  write(rest)
  return rest
}
