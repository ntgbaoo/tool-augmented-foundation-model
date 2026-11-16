import { useCallback, useEffect, useReducer, useRef } from 'react'
import { submitPrompt as defaultSubmitPrompt } from '@/api/prompt'
import { openPromptStream as defaultOpenPromptStream } from '@/api/promptStream'
import {
  conversationReducer,
  initialConversationState,
  responseCompleted,
  responseDeltaReceived,
  responseFailed,
  streamStarted,
  toolCallReceived,
  userMessageAdded,
} from '@/hooks/chat/conversationReducer'
import {
  AUDIO_RECORDING_PROMPT,
  MEDIA_KINDS,
  PROMPT_MAX_LENGTH,
  VOICE_MESSAGE_LABEL,
} from '@/constants/chat'
import { readFileAsBase64, toMediaPayload } from '@/utils/attachments'

function errorText(error, fallback) {
  return error instanceof Error && error.message ? error.message : fallback
}

async function encodeMedia(attachments) {
  return Promise.all(
    attachments.map(async (attachment) => {
      const data = await readFileAsBase64(attachment.file)
      return toMediaPayload({ ...attachment, data })
    }),
  )
}

export function useChat({
  submitPrompt = defaultSubmitPrompt,
  openPromptStream = defaultOpenPromptStream,
} = {}) {
  const [state, dispatch] = useReducer(
    conversationReducer,
    initialConversationState,
  )
  const streamRef = useRef(null)
  const isStreamingRef = useRef(false)
  const isMountedRef = useRef(true)

  useEffect(() => {
    isStreamingRef.current = state.isStreaming
  }, [state.isStreaming])

  useEffect(() => {
    isMountedRef.current = true
    return () => {
      isMountedRef.current = false
      streamRef.current?.close()
    }
  }, [])

  const sendMessage = useCallback(
    async ({ text, attachments = [] }) => {
      const trimmed = text.trim()
      const hasAudio = attachments.some(
        (attachment) => attachment.kind === MEDIA_KINDS.AUDIO,
      )
      if (
        (!trimmed && !hasAudio) ||
        trimmed.length > PROMPT_MAX_LENGTH ||
        isStreamingRef.current
      ) {
        return
      }
      const prompt = trimmed || AUDIO_RECORDING_PROMPT
      const displayText = trimmed || VOICE_MESSAGE_LABEL

      const assistantId = crypto.randomUUID()
      isStreamingRef.current = true
      dispatch(
        userMessageAdded({
          userId: crypto.randomUUID(),
          assistantId,
          text: displayText,
          attachments,
        }),
      )

      try {
        const media = await encodeMedia(attachments)
        const { prompt_request_id: promptRequestId } = await submitPrompt({
          prompt,
          media,
        })
        if (!promptRequestId) {
          throw new Error('The server did not return a prompt request id.')
        }
        if (!isMountedRef.current) return

        dispatch(streamStarted(assistantId))
        streamRef.current?.close()
        streamRef.current = openPromptStream(promptRequestId, {
          onToolCall: (event) => {
            dispatch(
              toolCallReceived(assistantId, {
                id: crypto.randomUUID(),
                reasoning: event.reasoning,
              }),
            )
          },
          onResponseDelta: (event) => {
            dispatch(
              responseDeltaReceived(assistantId, {
                id: crypto.randomUUID(),
                delta: event.response_delta ?? '',
              }),
            )
          },
          onComplete: (event) => {
            dispatch(responseCompleted(assistantId, event.complete_response ?? ''))
          },
          onFailed: (event) => {
            dispatch(
              responseFailed(
                assistantId,
                event.message || 'The response failed.',
              ),
            )
          },
          onError: (error) => {
            dispatch(
              responseFailed(
                assistantId,
                errorText(error, 'The response stream failed.'),
              ),
            )
          },
        })
      } catch (error) {
        if (!isMountedRef.current) return
        dispatch(
          responseFailed(
            assistantId,
            errorText(error, 'Could not send the message.'),
          ),
        )
      }
    },
    [openPromptStream, submitPrompt],
  )

  return {
    messages: state.messages,
    isStreaming: state.isStreaming,
    sendMessage,
  }
}
