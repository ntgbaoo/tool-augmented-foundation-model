import { ASSISTANT_BODY_CLASS } from '@/components/chat/typography'
import { cn } from '@/utils'

export function StreamingContent({ chunks }) {
  if (!chunks?.length) return null

  return (
    <div className={cn(ASSISTANT_BODY_CLASS, 'whitespace-pre-wrap')}>
      {chunks.map((chunk) => (
        <span key={chunk.id} className="animate-response-enter">
          {chunk.text}
        </span>
      ))}
    </div>
  )
}
