import { useCallback, useState } from 'react'
import { Composer } from '@/components/chat/Composer'
import { EmptyState } from '@/components/chat/EmptyState'
import { Logo } from '@/components/chat/Logo'
import { MessageList } from '@/components/chat/MessageList'
import { NewChatButton } from '@/components/chat/NewChatButton'
import { MAX_ATTACHMENTS, MEDIA_KINDS } from '@/constants/chat'
import { useAttachments } from '@/hooks/useAttachments'
import { useChat } from '@/hooks/useChat'
import { useVoiceRecorder } from '@/hooks/useVoiceRecorder'
import { convertRecordingToWav } from '@/utils/audio'
import { createAudioAttachment, revokeAttachmentPreview } from '@/utils/attachments'

export default function ChatPage() {
  const { messages, isStreaming, sendMessage, startNewChat } = useChat()
  const { attachments, errors, addFiles, addAttachment, removeAttachment, clear } =
    useAttachments()
  const [text, setText] = useState('')
  const [voiceError, setVoiceError] = useState(null)
  const isEmpty = messages.length === 0

  function handleNewChat() {
    startNewChat()
  }

  function handleSubmit() {
    const hasAudio = attachments.some(
      (attachment) => attachment.kind === MEDIA_KINDS.AUDIO,
    )
    if ((!text.trim() && !hasAudio) || isStreaming) return
    sendMessage({ text, attachments })
    setText('')
    clear()
    setVoiceError(null)
  }

  const handleRecorded = useCallback(
    async (blob) => {
      if (!blob || blob.size === 0) {
        setVoiceError('Recording was empty. Please try again.')
        return
      }
      try {
        const wav = await convertRecordingToWav(blob)
        const { attachment, error } = createAudioAttachment(wav)
        if (error || !attachment) {
          setVoiceError(error || 'Could not save the recording.')
          return
        }
        if (!addAttachment(attachment)) {
          revokeAttachmentPreview(attachment)
          return
        }
        setVoiceError(null)
      } catch {
        setVoiceError('Could not process the recording. Please try again.')
      }
    },
    [addAttachment],
  )

  const atAttachmentLimit = attachments.length >= MAX_ATTACHMENTS
  const { isRecording, isProcessing, error: recorderError, toggle } = useVoiceRecorder({
    onRecorded: handleRecorded,
    disabled: isStreaming || atAttachmentLimit,
  })

  const composer = (
    <Composer
      value={text}
      onChange={setText}
      onSubmit={handleSubmit}
      attachments={attachments}
      errors={errors}
      isStreaming={isStreaming}
      onAddFiles={addFiles}
      onRemoveAttachment={removeAttachment}
      isRecording={isRecording}
      isProcessing={isProcessing}
      onToggleRecord={() => {
        setVoiceError(null)
        toggle()
      }}
      recordError={voiceError || recorderError}
    />
  )

  return (
    <main className="flex h-svh flex-col overflow-hidden bg-background text-foreground scheme-dark">
      {isEmpty ? (
        <div className="flex flex-1 flex-col items-center justify-center px-4">
          <div className="flex w-full max-w-3xl flex-col items-center gap-8">
            <EmptyState />
            {composer}
          </div>
        </div>
      ) : (
        <>
          <header className="relative flex shrink-0 items-center justify-center px-4 py-3">
            <NewChatButton
              onClick={handleNewChat}
              className="absolute left-4"
            />
            <Logo size="sm" />
          </header>
          <MessageList messages={messages} />
          <div className="mx-auto w-full max-w-3xl shrink-0 px-4 pb-6">
            {composer}
          </div>
        </>
      )}
    </main>
  )
}
