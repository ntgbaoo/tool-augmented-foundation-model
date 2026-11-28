import { FINGERPRINT_STORAGE_KEY } from '@/constants/chat'
import { createId } from '@/utils/id'

const SIGNAL_SEPARATOR = '|'

let fingerprintPromise = null

function readStoredFingerprint() {
  try {
    const stored = localStorage.getItem(FINGERPRINT_STORAGE_KEY)
    if (typeof stored === 'string' && stored.length > 0) return stored
  } catch {
    // Storage can be blocked; the caller computes a hash instead.
  }
  return null
}

function storeFingerprint(fingerprintId) {
  try {
    localStorage.setItem(FINGERPRINT_STORAGE_KEY, fingerprintId)
  } catch {
    // Storage can be blocked; the computed hash is still returned.
  }
}

function signalText(value) {
  if (value == null) return ''
  return String(value)
}

function collectSignals() {
  const languages = Array.isArray(navigator.languages)
    ? navigator.languages.join(',')
    : ''
  const timeZone = Intl.DateTimeFormat().resolvedOptions().timeZone

  return [
    navigator.userAgent,
    navigator.language,
    languages,
    navigator.hardwareConcurrency,
    screen.width,
    screen.height,
    screen.colorDepth,
    timeZone,
    navigator.platform,
  ]
    .map(signalText)
    .join(SIGNAL_SEPARATOR)
}

async function hashSignals(signals) {
  if (typeof crypto?.subtle?.digest !== 'function') {
    return createId()
  }
  const digest = await crypto.subtle.digest(
    'SHA-256',
    new TextEncoder().encode(signals),
  )
  return Array.from(new Uint8Array(digest), (byte) =>
    byte.toString(16).padStart(2, '0'),
  ).join('')
}

async function createFingerprintId() {
  const stored = readStoredFingerprint()
  if (stored) return stored

  const fingerprintId = await hashSignals(collectSignals())
  storeFingerprint(fingerprintId)
  return fingerprintId
}

export async function getFingerprintId() {
  if (!fingerprintPromise) {
    fingerprintPromise = createFingerprintId().catch((error) => {
      fingerprintPromise = null
      throw error
    })
  }
  return fingerprintPromise
}
