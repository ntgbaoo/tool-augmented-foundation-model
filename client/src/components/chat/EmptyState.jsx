import { Logo } from '@/components/chat/Logo'
import { EMPTY_STATE_HEADING } from '@/constants/chat'
import { cn } from '@/utils'

export function EmptyState({ className }) {
  return (
    <div className={cn('flex flex-col items-center gap-5', className)}>
      <Logo size="lg" />
      <h1 className="text-center text-3xl font-medium tracking-tight">
        {EMPTY_STATE_HEADING}
      </h1>
    </div>
  )
}
