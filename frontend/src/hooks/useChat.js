import { useCallback, useEffect, useReducer, useRef } from 'react'
import { submitPrompt as defaultSubmitPrompt } from '@/api/prompt'
import { openPromptStream as defaultOpenPromptStream } from '@/api/promptStream'
import {
  conversationReducer,
  conversationReset,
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
import { getFingerprintId as defaultGetFingerprintId } from '@/utils/fingerprint'
import { createId } from '@/utils/id'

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
  getFingerprintId = defaultGetFingerprintId,
} = {}) {
  const [state, dispatch] = useReducer(
    conversationReducer,
    initialConversationState,
  )
  const streamRef = useRef(null)
  const isStreamingRef = useRef(false)
  const isMountedRef = useRef(true)
  const conversationIdRef = useRef(null)
  const chatSessionRef = useRef(0)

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

      const assistantId = createId()
      const session = chatSessionRef.current
      const conversationId = conversationIdRef.current
      isStreamingRef.current = true
      dispatch(
        userMessageAdded({
          userId: createId(),
          assistantId,
          text: displayText,
          attachments,
        }),
      )

      try {
        const [media, fingerprintId] = await Promise.all([
          encodeMedia(attachments),
          getFingerprintId(),
        ])
        if (!isMountedRef.current || session !== chatSessionRef.current) return

        const {
          prompt_request_id: promptRequestId,
          conversation_id: nextConversationId,
        } = await submitPrompt({
          prompt,
          media,
          fingerprintId,
          conversationId,
        })
        if (!isMountedRef.current || session !== chatSessionRef.current) return

        if (nextConversationId) conversationIdRef.current = nextConversationId
        if (!promptRequestId) {
          throw new Error('The server did not return a prompt request id.')
        }

        dispatch(streamStarted(assistantId))
        streamRef.current?.close()
        streamRef.current = openPromptStream(promptRequestId, {
          onToolCall: (event) => {
            if (session !== chatSessionRef.current) return
            dispatch(
              toolCallReceived(assistantId, {
                id: createId(),
                reasoning: event.reasoning,
              }),
            )
          },
          onResponseDelta: (event) => {
            if (session !== chatSessionRef.current) return
            dispatch(
              responseDeltaReceived(assistantId, {
                id: createId(),
                delta: event.response_delta ?? '',
              }),
            )
          },
          onComplete: (event) => {
            if (session !== chatSessionRef.current) return
            dispatch(responseCompleted(assistantId, event.complete_response ?? ''))
          },
          onFailed: (event) => {
            if (session !== chatSessionRef.current) return
            dispatch(
              responseFailed(
                assistantId,
                event.message || 'The response failed.',
              ),
            )
          },
          onError: (error) => {
            if (session !== chatSessionRef.current) return
            dispatch(
              responseFailed(
                assistantId,
                errorText(error, 'The response stream failed.'),
              ),
            )
          },
        })
      } catch (error) {
        if (!isMountedRef.current || session !== chatSessionRef.current) return
        dispatch(
          responseFailed(
            assistantId,
            errorText(error, 'Could not send the message.'),
          ),
        )
      }
    },
    [getFingerprintId, openPromptStream, submitPrompt],
  )

  const startNewChat = useCallback(() => {
    chatSessionRef.current += 1
    streamRef.current?.close()
    streamRef.current = null
    conversationIdRef.current = null
    isStreamingRef.current = false
    dispatch(conversationReset())
  }, [])

  return {
    messages: state.messages,
    isStreaming: state.isStreaming,
    sendMessage,
    startNewChat,
  }
}
