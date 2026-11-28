import { ChevronRight } from 'lucide-react'
import { ToolCallItem } from '@/components/chat/ToolCallItem'
import { TOOL_CALL_STATUS } from '@/constants/chat'
import { cn } from '@/utils'

function ToolCallItems({ toolCalls }) {
  return toolCalls.map((toolCall) => (
    <li key={toolCall.id}>
      <ToolCallItem toolCall={toolCall} />
    </li>
  ))
}

function stepsLabel(count) {
  return count === 1 ? '1 step' : `${count} steps`
}

export function ToolCallList({ toolCalls, collapsible = false }) {
  if (!toolCalls?.length) return null

  const isWaiting = toolCalls.some(
    (toolCall) => toolCall.status === TOOL_CALL_STATUS.RUNNING,
  )
  const items = <ToolCallItems toolCalls={toolCalls} />

  if (!collapsible) {
    return (
      <ul
        className={cn('flex flex-col gap-2', isWaiting && 'animate-status-shade')}
        aria-label="Tool activity"
      >
        {items}
      </ul>
    )
  }

  return (
    <details className="group">
      <summary className="flex w-fit cursor-pointer list-none items-center gap-1 text-sm text-muted-foreground select-none [&::-webkit-details-marker]:hidden">
        <ChevronRight
          className="size-4 shrink-0 transition-transform group-open:rotate-90"
          aria-hidden="true"
        />
        {stepsLabel(toolCalls.length)}
      </summary>
      <ul className="mt-2 flex flex-col gap-2" aria-label="Tool activity">
        {items}
      </ul>
    </details>
  )
}
