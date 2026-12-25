// The user profile (facts the user stated about themselves) is kept in this
// browser only, across chats, and can be cleared or switched off.

const PROFILE_KEY = 'opsonafit-profile'
const REMEMBER_KEY = 'opsonafit-remember'

export const loadProfile = () => localStorage.getItem(PROFILE_KEY) ?? ''
export const loadRemember = () => localStorage.getItem(REMEMBER_KEY) !== 'off'

export function saveProfile(profile: string) {
  if (profile) localStorage.setItem(PROFILE_KEY, profile)
  else localStorage.removeItem(PROFILE_KEY)
}

export function saveRemember(on: boolean) {
  localStorage.setItem(REMEMBER_KEY, on ? 'on' : 'off')
}
