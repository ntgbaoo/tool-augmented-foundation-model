import { buildApiUrl } from '@/api/client'
import { PROMPT_STREAM_PATH } from '@/constants/api'
import { STREAM_EVENT_TYPES } from '@/constants/chat'

const STREAM_EVENT_HANDLERS = {
  [STREAM_EVENT_TYPES.TOOL_CALL]: 'onToolCall',
  [STREAM_EVENT_TYPES.RESPONSE_DELTA]: 'onResponseDelta',
  [STREAM_EVENT_TYPES.COMPLETE_RESPONSE]: 'onComplete',
  [STREAM_EVENT_TYPES.FAILED]: 'onFailed',
}

const TERMINAL_STREAM_EVENTS = new Set([
  STREAM_EVENT_TYPES.COMPLETE_RESPONSE,
  STREAM_EVENT_TYPES.FAILED,
])

function parseStreamEvent(data) {
  return JSON.parse(data)
}

export function openPromptStream(promptRequestId, handlers) {
  const source = new EventSource(
    buildApiUrl(PROMPT_STREAM_PATH, { prompt_request_id: promptRequestId }),
  )
  let receivedTerminalEvent = false

  function close() {
    source.close()
  }

  for (const [eventType, handlerName] of Object.entries(STREAM_EVENT_HANDLERS)) {
    source.addEventListener(eventType, (event) => {
      let payload
      try {
        payload = parseStreamEvent(event.data)
      } catch (error) {
        if (receivedTerminalEvent) return
        receivedTerminalEvent = true
        close()
        handlers.onError?.(error)
        return
      }

      handlers[handlerName]?.(payload)
      if (!TERMINAL_STREAM_EVENTS.has(eventType)) return
      receivedTerminalEvent = true
      close()
    })
  }

  source.onerror = () => {
    // EventSource reconnects after a drop. Closing here stops that, and a
    // terminal event has already finished the turn so this is not a failure.
    if (receivedTerminalEvent) return
    receivedTerminalEvent = true
    close()
    handlers.onError?.(new Error('The response stream was interrupted.'))
  }

  return { close }
}
