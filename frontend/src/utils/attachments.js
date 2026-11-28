import {
  ACCEPTED_MEDIA_TYPES,
  MAX_ATTACHMENT_BYTES,
  MAX_ATTACHMENTS,
  MEDIA_KINDS,
  RECORDER_MIME_TYPES,
  VOICE_MESSAGE_LABEL,
} from '@/constants/chat'
import { createId } from '@/utils/id'

const CSV_EXTENSION = '.csv'
const CSV_CONTENT_TYPE = 'text/csv'
const MAX_ATTACHMENT_MB = MAX_ATTACHMENT_BYTES / (1024 * 1024)

function extensionOf(filename) {
  const dot = filename.lastIndexOf('.')
  if (dot <= 0) return ''
  return filename.slice(dot).toLowerCase()
}

function browserType(file) {
  return (file.type || '').trim().toLowerCase()
}

export function resolveContentType(file) {
  const type = browserType(file)
  if (ACCEPTED_MEDIA_TYPES[MEDIA_KINDS.IMAGE].includes(type)) return type
  if (ACCEPTED_MEDIA_TYPES[MEDIA_KINDS.CSV].includes(type)) return CSV_CONTENT_TYPE
  if (type.startsWith('audio/webm')) return 'audio/webm'
  if (type.startsWith('audio/mp4') || type.startsWith('audio/x-m4a')) return 'audio/mp4'
  if (ACCEPTED_MEDIA_TYPES[MEDIA_KINDS.AUDIO]?.includes(type)) return type
  // Browsers often report an empty or generic type for .csv files.
  if (extensionOf(file.name) === CSV_EXTENSION) return CSV_CONTENT_TYPE
  return type
}

export function resolveMediaKind(file) {
  const contentType = resolveContentType(file)
  if (ACCEPTED_MEDIA_TYPES[MEDIA_KINDS.IMAGE].includes(contentType)) {
    return MEDIA_KINDS.IMAGE
  }
  if (ACCEPTED_MEDIA_TYPES[MEDIA_KINDS.CSV].includes(contentType)) {
    return MEDIA_KINDS.CSV
  }
  if (ACCEPTED_MEDIA_TYPES[MEDIA_KINDS.AUDIO].includes(contentType)) {
    return MEDIA_KINDS.AUDIO
  }
  return null
}

function createAttachment(file, kind) {
  return {
    id: createId(),
    file,
    name: file.name,
    size: file.size,
    kind,
    contentType: resolveContentType(file),
    previewUrl:
      kind === MEDIA_KINDS.IMAGE || kind === MEDIA_KINDS.AUDIO
        ? URL.createObjectURL(file)
        : null,
  }
}

export function validateAttachments(existing, incomingFiles) {
  const accepted = []
  const errors = []
  let remaining = MAX_ATTACHMENTS - existing.length
  let reportedLimit = false

  for (const file of Array.from(incomingFiles ?? [])) {
    const kind = resolveMediaKind(file)
    if (!kind || kind === MEDIA_KINDS.AUDIO) {
      errors.push(
        `${file.name} is not supported. Attach a PNG, JPEG, WebP image, or a CSV file.`,
      )
      continue
    }
    if (file.size > MAX_ATTACHMENT_BYTES) {
      errors.push(`${file.name} is larger than ${MAX_ATTACHMENT_MB} MB.`)
      continue
    }
    if (remaining <= 0) {
      if (!reportedLimit) {
        errors.push(`You can attach up to ${MAX_ATTACHMENTS} files.`)
        reportedLimit = true
      }
      continue
    }
    accepted.push(createAttachment(file, kind))
    remaining -= 1
  }

  return { accepted, errors }
}

export function readFileAsBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const result = String(reader.result ?? '')
      const marker = 'base64,'
      const markerIndex = result.indexOf(marker)
      resolve(markerIndex >= 0 ? result.slice(markerIndex + marker.length) : result)
    }
    reader.onerror = () => {
      reject(reader.error ?? new Error(`Could not read ${file.name}`))
    }
    reader.readAsDataURL(file)
  })
}

export function toMediaPayload(attachment) {
  return {
    kind: attachment.kind,
    content_type: attachment.contentType,
    data: attachment.data,
  }
}

export function revokeAttachmentPreview(attachment) {
  if (attachment?.previewUrl) URL.revokeObjectURL(attachment.previewUrl)
}

function preferredRecorderMimeType() {
  if (typeof MediaRecorder === 'undefined') return ''
  return (
    RECORDER_MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type)) ?? ''
  )
}

export function recorderMimeType() {
  return preferredRecorderMimeType()
}

export function createAudioAttachment(blob) {
  const file = new File([blob], 'voice-message.wav', { type: 'audio/wav' })
  if (file.size === 0) {
    return { error: 'Recording was empty. Please try again.' }
  }
  if (file.size > MAX_ATTACHMENT_BYTES) {
    return { error: `Recording is larger than ${MAX_ATTACHMENT_MB} MB.` }
  }
  return {
    attachment: {
      ...createAttachment(file, MEDIA_KINDS.AUDIO),
      name: VOICE_MESSAGE_LABEL,
    },
  }
}
