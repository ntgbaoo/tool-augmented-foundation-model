import {
  ASSISTANT_STATUS,
  MESSAGE_ROLES,
  TOOL_CALL_STATUS,
} from '@/constants/chat'

export const ConversationActionType = {
  USER_MESSAGE_ADDED: 'USER_MESSAGE_ADDED',
  STREAM_STARTED: 'STREAM_STARTED',
  TOOL_CALL_RECEIVED: 'TOOL_CALL_RECEIVED',
  RESPONSE_DELTA_RECEIVED: 'RESPONSE_DELTA_RECEIVED',
  RESPONSE_COMPLETED: 'RESPONSE_COMPLETED',
  RESPONSE_FAILED: 'RESPONSE_FAILED',
  CONVERSATION_RESET: 'CONVERSATION_RESET',
}

export const initialConversationState = {
  messages: [],
  isStreaming: false,
}

export function userMessageAdded({ userId, assistantId, text, attachments }) {
  return {
    type: ConversationActionType.USER_MESSAGE_ADDED,
    userId,
    assistantId,
    text,
    attachments,
  }
}

export function streamStarted(assistantId) {
  return { type: ConversationActionType.STREAM_STARTED, assistantId }
}

export function toolCallReceived(assistantId, { id, reasoning }) {
  return {
    type: ConversationActionType.TOOL_CALL_RECEIVED,
    assistantId,
    id,
    reasoning,
  }
}

export function responseDeltaReceived(assistantId, { id, delta }) {
  return {
    type: ConversationActionType.RESPONSE_DELTA_RECEIVED,
    assistantId,
    id,
    delta,
  }
}

export function responseCompleted(assistantId, content) {
  return {
    type: ConversationActionType.RESPONSE_COMPLETED,
    assistantId,
    content,
  }
}

export function responseFailed(assistantId, error) {
  return {
    type: ConversationActionType.RESPONSE_FAILED,
    assistantId,
    error,
  }
}

export function conversationReset() {
  return { type: ConversationActionType.CONVERSATION_RESET }
}

function updateAssistant(messages, assistantId, updater) {
  return messages.map((message) =>
    message.id === assistantId ? updater(message) : message,
  )
}

function markRunningDone(toolCalls) {
  return toolCalls.map((toolCall) =>
    toolCall.status === TOOL_CALL_STATUS.RUNNING
      ? { ...toolCall, status: TOOL_CALL_STATUS.DONE }
      : toolCall,
  )
}

function markLastRunningFailed(toolCalls) {
  let lastRunningIndex = -1
  toolCalls.forEach((toolCall, index) => {
    if (toolCall.status === TOOL_CALL_STATUS.RUNNING) lastRunningIndex = index
  })
  if (lastRunningIndex === -1) return toolCalls
  return toolCalls.map((toolCall, index) =>
    index === lastRunningIndex
      ? { ...toolCall, status: TOOL_CALL_STATUS.FAILED }
      : toolCall,
  )
}

export function conversationReducer(state, action) {
  switch (action.type) {
    case ConversationActionType.USER_MESSAGE_ADDED:
      return {
        messages: [
          ...state.messages,
          {
            id: action.userId,
            role: MESSAGE_ROLES.USER,
            text: action.text,
            attachments: action.attachments,
          },
          {
            id: action.assistantId,
            role: MESSAGE_ROLES.ASSISTANT,
            status: ASSISTANT_STATUS.SUBMITTING,
            toolCalls: [],
            content: '',
            chunks: [],
            error: null,
          },
        ],
        isStreaming: true,
      }
    case ConversationActionType.STREAM_STARTED:
      return {
        ...state,
        messages: updateAssistant(state.messages, action.assistantId, (message) => ({
          ...message,
          status: ASSISTANT_STATUS.STREAMING,
        })),
      }
    case ConversationActionType.TOOL_CALL_RECEIVED:
      return {
        ...state,
        messages: updateAssistant(state.messages, action.assistantId, (message) => ({
          ...message,
          toolCalls: [
            ...markRunningDone(message.toolCalls),
            {
              id: action.id,
              reasoning: action.reasoning,
              status: TOOL_CALL_STATUS.RUNNING,
            },
          ],
        })),
      }
    case ConversationActionType.RESPONSE_DELTA_RECEIVED: {
      const delta = action.delta ?? ''
      if (!delta) return state
      return {
        ...state,
        messages: updateAssistant(state.messages, action.assistantId, (message) => ({
          ...message,
          toolCalls: markRunningDone(message.toolCalls),
          content: message.content + delta,
          chunks: [...message.chunks, { id: action.id, text: delta }],
        })),
      }
    }
    case ConversationActionType.RESPONSE_COMPLETED:
      return {
        messages: updateAssistant(state.messages, action.assistantId, (message) => ({
          ...message,
          toolCalls: markRunningDone(message.toolCalls),
          content: action.content,
          status: ASSISTANT_STATUS.COMPLETE,
        })),
        isStreaming: false,
      }
    case ConversationActionType.RESPONSE_FAILED:
      return {
        messages: updateAssistant(state.messages, action.assistantId, (message) => ({
          ...message,
          toolCalls: markLastRunningFailed(message.toolCalls),
          error: action.error,
          status: ASSISTANT_STATUS.FAILED,
        })),
        isStreaming: false,
      }
    case ConversationActionType.CONVERSATION_RESET:
      return initialConversationState
    default:
      return state
  }
}
