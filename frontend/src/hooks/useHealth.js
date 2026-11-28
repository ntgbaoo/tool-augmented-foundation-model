import { useEffect, useState } from 'react'
import { getHealth } from '@/api/health'

export function useHealth() {
  const [status, setStatus] = useState('loading')
  const [error, setError] = useState(null)

  useEffect(() => {
    let cancelled = false
    getHealth()
      .then((body) => {
        if (!cancelled) {
          setStatus(body.status ?? 'unknown')
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setStatus('error')
          setError(err instanceof Error ? err.message : 'Health check failed')
        }
      })
    return () => {
      cancelled = true
    }
  }, [])

  return { status, error }
}
