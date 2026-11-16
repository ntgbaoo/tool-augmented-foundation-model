import { apiPost } from '@/api/client'
import { PROMPT_SUBMIT_PATH } from '@/constants/api'

export function submitPrompt({ prompt, media }) {
  const body = { prompt }
  if (media?.length) body.media = media
  return apiPost(PROMPT_SUBMIT_PATH, body)
}
