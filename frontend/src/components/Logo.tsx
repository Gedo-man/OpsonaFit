export function Logo({ size = 32 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true">
      <rect width="64" height="64" rx="16" fill="var(--brand)" />
      <path d="M20 44c0-14 9-24 26-26-1 17-11 26-24 26" fill="var(--brand-soft)" />
      <path d="M20 46c5-9 11-15 19-20" stroke="var(--brand)" strokeWidth="3" fill="none" strokeLinecap="round" />
    </svg>
  )
}
