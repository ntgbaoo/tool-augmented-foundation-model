import { HEALTH_PATH } from '@/constants/api'
import { apiGet } from '@/api/client'

export function getHealth() {
  return apiGet(HEALTH_PATH)
}
