import { ArrowUp } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/utils'

export function SendButton({ disabled, className }) {
  return (
    <Button
      type="submit"
      size="icon"
      className={cn('rounded-full', className)}
      disabled={disabled}
      aria-label="Send message"
    >
      <ArrowUp />
    </Button>
  )
}
