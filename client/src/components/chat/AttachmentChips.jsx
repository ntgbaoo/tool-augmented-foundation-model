import { FileSpreadsheet, Mic, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { MEDIA_KINDS, VOICE_MESSAGE_LABEL } from '@/constants/chat'
import { cn } from '@/utils'

function RemoveButton({ name, onRemove }) {
  return (
    <Button
      type="button"
      variant="ghost"
      size="icon-xs"
      className="rounded-full"
      aria-label={`Remove ${name}`}
      onClick={onRemove}
    >
      <X />
    </Button>
  )
}

function ImageChip({ attachment, onRemove }) {
  return (
    <div className="relative">
      <img
        src={attachment.previewUrl}
        alt={attachment.name}
        className="size-16 rounded-xl object-cover"
      />
      {onRemove ? (
        <div className="absolute -top-1 -right-1">
          <RemoveButton
            name={attachment.name}
            onRemove={() => onRemove(attachment.id)}
          />
        </div>
      ) : null}
    </div>
  )
}

function CsvChip({ attachment, onRemove }) {
  return (
    <div className="flex max-w-56 items-center gap-2 rounded-xl border border-border bg-background px-2.5 py-2">
      <FileSpreadsheet className="size-4 shrink-0 text-muted-foreground" />
      <span className="truncate text-sm">{attachment.name}</span>
      {onRemove ? (
        <RemoveButton
          name={attachment.name}
          onRemove={() => onRemove(attachment.id)}
        />
      ) : null}
    </div>
  )
}

function AudioChip({ attachment, onRemove }) {
  return (
    <div className="flex max-w-72 items-center gap-2 rounded-xl border border-border bg-background px-2.5 py-2">
      <Mic className="size-4 shrink-0 text-muted-foreground" />
      <div className="min-w-0 flex-1">
        <p className="truncate text-sm">{VOICE_MESSAGE_LABEL}</p>
        {attachment.previewUrl ? (
          <audio
            src={attachment.previewUrl}
            controls
            className="mt-1 h-8 w-full max-w-52"
          />
        ) : null}
      </div>
      {onRemove ? (
        <RemoveButton
          name={attachment.name}
          onRemove={() => onRemove(attachment.id)}
        />
      ) : null}
    </div>
  )
}

const CHIP_COMPONENTS = {
  [MEDIA_KINDS.IMAGE]: ImageChip,
  [MEDIA_KINDS.CSV]: CsvChip,
  [MEDIA_KINDS.AUDIO]: AudioChip,
}

export function AttachmentChips({ attachments, onRemove, className }) {
  if (!attachments?.length) return null

  return (
    <ul className={cn('flex flex-wrap gap-2', className)}>
      {attachments.map((attachment) => {
        const Chip = CHIP_COMPONENTS[attachment.kind]
        if (!Chip) return null
        return (
          <li key={attachment.id}>
            <Chip attachment={attachment} onRemove={onRemove} />
          </li>
        )
      })}
    </ul>
  )
}
