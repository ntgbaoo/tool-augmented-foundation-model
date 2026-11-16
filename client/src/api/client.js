const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

export { apiBaseUrl }

export function buildApiUrl(path, query) {
  const url = new URL(`${apiBaseUrl}${path}`)
  const params = new URLSearchParams()
  if (query) {
    for (const [key, value] of Object.entries(query)) {
      if (value != null) params.set(key, String(value))
    }
  }
  const search = params.toString()
  if (search) url.search = search
  return url.toString()
}

function detailText(detail) {
  if (typeof detail === 'string' && detail) return detail
  if (!Array.isArray(detail)) return null
  const messages = detail.map((item) => item?.msg).filter(Boolean)
  return messages.length ? messages.join('; ') : null
}

async function errorMessage(response) {
  try {
    const payload = await response.json()
    const message = detailText(payload?.detail)
    if (message) return message
  } catch {
    // The body was not JSON; fall through to the status message.
  }
  return `Request failed: ${response.status}`
}

async function request(path, init) {
  const response = await fetch(buildApiUrl(path), init)
  if (!response.ok) {
    throw new Error(await errorMessage(response))
  }
  return response.json()
}

export function apiGet(path) {
  return request(path)
}

export function apiPost(path, body) {
  return request(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}
