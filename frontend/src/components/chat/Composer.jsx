import { useEffect, useRef } from 'react'
import { AttachButton } from '@/components/chat/AttachButton'
import { AttachmentChips } from '@/components/chat/AttachmentChips'
import { MicButton } from '@/components/chat/MicButton'
import { SendButton } from '@/components/chat/SendButton'
import {
  MAX_ATTACHMENTS,
  MEDIA_KINDS,
  PROMPT_MAX_LENGTH,
  PROMPT_PLACEHOLDER,
  RECORDING_PLACEHOLDER,
} from '@/constants/chat'
import { cn } from '@/utils'

export function Composer({
  value,
  onChange,
  onSubmit,
  attachments,
  errors,
  isStreaming,
  onAddFiles,
  onRemoveAttachment,
  isRecording = false,
  isProcessing = false,
  onToggleRecord,
  recordError,
  className,
}) {
  const textareaRef = useRef(null)
  const trimmed = value.trim()
  const hasAudio = attachments?.some(
    (attachment) => attachment.kind === MEDIA_KINDS.AUDIO,
  )
  const voiceBusy = isRecording || isProcessing
  const atAttachmentLimit = (attachments?.length ?? 0) >= MAX_ATTACHMENTS
  const canSend =
    !isStreaming &&
    !voiceBusy &&
    ((trimmed.length > 0 && trimmed.length <= PROMPT_MAX_LENGTH) || hasAudio)

  useEffect(() => {
    const textarea = textareaRef.current
    if (!textarea) return
    textarea.style.height = 'auto'
    textarea.style.height = `${textarea.scrollHeight}px`
  }, [value])

  function handleSubmit(event) {
    event.preventDefault()
    if (!canSend) return
    onSubmit()
  }

  function handleKeyDown(event) {
    if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) {
      return
    }
    event.preventDefault()
    if (!canSend) return
    onSubmit()
  }

  return (
    <form onSubmit={handleSubmit} className={cn('w-full', className)}>
      <div className="rounded-[28px] border border-border bg-muted px-2 py-2">
        <AttachmentChips
          attachments={attachments}
          onRemove={onRemoveAttachment}
          className="px-2 pt-1 pb-2"
        />
        <div className="flex items-end gap-1">
          <AttachButton
            disabled={isStreaming || voiceBusy}
            onFiles={onAddFiles}
          />
          <textarea
            ref={textareaRef}
            rows={1}
            value={value}
            disabled={isStreaming || voiceBusy}
            maxLength={PROMPT_MAX_LENGTH}
            placeholder={voiceBusy ? RECORDING_PLACEHOLDER : PROMPT_PLACEHOLDER}
            aria-label={PROMPT_PLACEHOLDER}
            onChange={(event) => onChange(event.target.value)}
            onKeyDown={handleKeyDown}
            className="max-h-40 min-h-8 flex-1 resize-none bg-transparent px-1 py-1.5 text-sm leading-6 outline-none placeholder:text-muted-foreground disabled:opacity-50"
          />
          <MicButton
            isRecording={isRecording}
            disabled={
              isStreaming || isProcessing || (!isRecording && atAttachmentLimit)
            }
            onClick={onToggleRecord}
          />
          <SendButton disabled={!canSend} />
        </div>
      </div>
      {recordError ? (
        <p className="mt-2 px-3 text-sm text-destructive" role="alert">
          {recordError}
        </p>
      ) : null}
      {errors?.length ? (
        <ul className="mt-2 space-y-1 px-3" role="alert">
          {errors.map((error, index) => (
            <li key={`${error}-${index}`} className="text-sm text-destructive">
              {error}
            </li>
          ))}
        </ul>
      ) : null}
    </form>
  )
}
