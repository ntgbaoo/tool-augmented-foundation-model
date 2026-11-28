import { Mic, Pause } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/utils'

export function MicButton({ isRecording, disabled, onClick, className }) {
  const Icon = isRecording ? Pause : Mic

  return (
    <Button
      type="button"
      variant="ghost"
      size="icon"
      className={cn(
        isRecording && 'bg-destructive/15 text-destructive hover:bg-destructive/20',
        className,
      )}
      disabled={disabled}
      aria-label={isRecording ? 'Pause recording' : 'Record voice message'}
      aria-pressed={isRecording}
      onClick={onClick}
    >
      <Icon />
    </Button>
  )
}
