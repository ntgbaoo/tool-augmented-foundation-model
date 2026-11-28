import { AlertCircle, Check, Circle } from 'lucide-react'
import { TOOL_CALL_STATUS } from '@/constants/chat'

const TOOL_STATUS_ICON = {
  [TOOL_CALL_STATUS.RUNNING]: Circle,
  [TOOL_CALL_STATUS.DONE]: Check,
  [TOOL_CALL_STATUS.FAILED]: AlertCircle,
}

export function ToolCallItem({ toolCall }) {
  const Icon = TOOL_STATUS_ICON[toolCall.status] ?? AlertCircle

  return (
    <div className="flex items-start gap-2 text-sm text-muted-foreground">
      <Icon className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
      <p className="leading-5">
        <span className="sr-only">{toolCall.status}. </span>
        {toolCall.reasoning}
      </p>
    </div>
  )
}
