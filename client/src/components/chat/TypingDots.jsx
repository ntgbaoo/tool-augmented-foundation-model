export function TypingDots({ label = 'Assistant is responding' }) {
  return (
    <div className="flex items-center gap-1 py-1" aria-label={label}>
      <span className="size-1.5 rounded-full bg-muted-foreground animate-typing-dot" />
      <span className="size-1.5 rounded-full bg-muted-foreground animate-typing-dot [animation-delay:160ms]" />
      <span className="size-1.5 rounded-full bg-muted-foreground animate-typing-dot [animation-delay:320ms]" />
    </div>
  )
}
