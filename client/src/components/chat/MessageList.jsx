import { useEffect, useRef } from 'react'
import { AssistantMessage } from '@/components/chat/AssistantMessage'
import { UserMessage } from '@/components/chat/UserMessage'
import { MESSAGE_ROLES } from '@/constants/chat'

const MESSAGE_COMPONENTS = {
  [MESSAGE_ROLES.USER]: UserMessage,
  [MESSAGE_ROLES.ASSISTANT]: AssistantMessage,
}

export function MessageList({ messages }) {
  const endRef = useRef(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'end' })
  }, [messages])

  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto flex w-full max-w-3xl flex-col gap-8 px-4 py-8">
        {messages.map((message) => {
          const Message = MESSAGE_COMPONENTS[message.role]
          if (!Message) return null
          return <Message key={message.id} message={message} />
        })}
        <div ref={endRef} />
      </div>
    </div>
  )
}
