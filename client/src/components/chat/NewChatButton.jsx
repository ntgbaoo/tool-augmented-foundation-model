import { SquarePen } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { NEW_CHAT_LABEL } from '@/constants/chat'
import { cn } from '@/utils'

export function NewChatButton({ onClick, className }) {
  return (
    <Button
      type="button"
      variant="ghost"
      size="sm"
      className={cn(className)}
      onClick={onClick}
      aria-label={NEW_CHAT_LABEL}
    >
      <SquarePen />
      {NEW_CHAT_LABEL}
    </Button>
  )
}
