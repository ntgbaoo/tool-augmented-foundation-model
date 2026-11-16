import { THINKING_LABEL } from '@/constants/chat'

export function ThinkingIndicator() {
  return (
    <p className="thinking-shimmer w-fit text-base" aria-live="polite">
      {THINKING_LABEL}
    </p>
  )
}
