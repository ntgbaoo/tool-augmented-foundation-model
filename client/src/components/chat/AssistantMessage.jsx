import { ResponseContent } from '@/components/chat/ResponseContent'
import { StreamingContent } from '@/components/chat/StreamingContent'
import { ThinkingIndicator } from '@/components/chat/ThinkingIndicator'
import { ToolCallList } from '@/components/chat/ToolCallList'
import { TypingDots } from '@/components/chat/TypingDots'
import { ASSISTANT_STATUS } from '@/constants/chat'

const PENDING_STATUSES = new Set([
  ASSISTANT_STATUS.SUBMITTING,
  ASSISTANT_STATUS.STREAMING,
])

export function AssistantMessage({ message }) {
  const isPending = PENDING_STATUSES.has(message.status)
  const hasTools = Boolean(message.toolCalls?.length)
  const hasContent = Boolean(message.content)
  const streamedInChunks = Boolean(message.chunks?.length)
  const showThinking = isPending && !hasTools && !hasContent
  const showTyping = isPending && hasTools && !hasContent

  return (
    <div className="flex max-w-full flex-col gap-3">
      {showThinking ? <ThinkingIndicator /> : null}
      <ToolCallList
        toolCalls={message.toolCalls}
        collapsible={!isPending}
      />
      {isPending && streamedInChunks ? (
        <StreamingContent chunks={message.chunks} />
      ) : null}
      {!isPending && hasContent ? (
        <ResponseContent content={message.content} animate={!streamedInChunks} />
      ) : null}
      {showTyping ? <TypingDots /> : null}
      {message.status === ASSISTANT_STATUS.FAILED && message.error ? (
        <p className="text-sm text-destructive" role="alert">
          {message.error}
        </p>
      ) : null}
    </div>
  )
}
