import { apiPost } from '@/api/client'
import { PROMPT_SUBMIT_PATH } from '@/constants/api'

export function submitPrompt({ prompt, media, fingerprintId, conversationId }) {
  const body = {
    prompt,
    fingerprint_id: fingerprintId,
    conversation_id: conversationId ?? null,
  }
  if (media?.length) body.media = media
  return apiPost(PROMPT_SUBMIT_PATH, body)
}
