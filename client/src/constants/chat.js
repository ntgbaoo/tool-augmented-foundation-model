export const STREAM_EVENT_TYPES = {
  TOOL_CALL: 'tool_call',
  RESPONSE_DELTA: 'response_delta',
  COMPLETE_RESPONSE: 'complete_response',
  FAILED: 'failed',
}

export const MESSAGE_ROLES = {
  USER: 'user',
  ASSISTANT: 'assistant',
}

export const ASSISTANT_STATUS = {
  SUBMITTING: 'submitting',
  STREAMING: 'streaming',
  COMPLETE: 'complete',
  FAILED: 'failed',
}

export const TOOL_CALL_STATUS = {
  RUNNING: 'running',
  DONE: 'done',
  FAILED: 'failed',
}

export const MEDIA_KINDS = {
  IMAGE: 'image',
  CSV: 'csv',
  AUDIO: 'audio',
}

export const ACCEPTED_MEDIA_TYPES = {
  [MEDIA_KINDS.IMAGE]: ['image/png', 'image/jpeg', 'image/jpg', 'image/webp'],
  [MEDIA_KINDS.CSV]: ['text/csv'],
  [MEDIA_KINDS.AUDIO]: [
    'audio/mpeg',
    'audio/mp3',
    'audio/wav',
    'audio/x-wav',
    'audio/mp4',
    'audio/x-m4a',
    'audio/webm',
  ],
}

export const MAX_ATTACHMENTS = 5
export const MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024
export const PROMPT_MAX_LENGTH = 1000
export const PROMPT_PLACEHOLDER = 'Ask anything'
export const EMPTY_STATE_HEADING = 'Where should we begin?'
export const FINGERPRINT_STORAGE_KEY = 'fingerprint_id'
export const NEW_CHAT_LABEL = 'New chat'
export const THINKING_LABEL = 'Thinking'
export const AUDIO_RECORDING_PROMPT =
  'Transcribe this audio and respond to the spoken request.'
export const VOICE_MESSAGE_LABEL = 'Voice message'
export const RECORDING_PLACEHOLDER = 'Listening…'
export const RECORDER_MIME_TYPES = [
  'audio/webm;codecs=opus',
  'audio/webm',
  'audio/mp4',
]
export const ACCEPTED_FILE_INPUT = [
  ...ACCEPTED_MEDIA_TYPES[MEDIA_KINDS.IMAGE],
  ...ACCEPTED_MEDIA_TYPES[MEDIA_KINDS.CSV],
  '.csv',
].join(',')
