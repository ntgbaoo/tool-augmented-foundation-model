import { useCallback, useEffect, useRef, useState } from 'react'
import { MAX_ATTACHMENTS } from '@/constants/chat'
import {
  revokeAttachmentPreview,
  validateAttachments,
} from '@/utils/attachments'

export function useAttachments() {
  const [attachments, setAttachments] = useState([])
  const [errors, setErrors] = useState([])
  const attachmentsRef = useRef(attachments)

  useEffect(() => {
    return () => {
      attachmentsRef.current.forEach(revokeAttachmentPreview)
    }
  }, [])

  const addAttachment = useCallback((attachment) => {
    if (attachmentsRef.current.length >= MAX_ATTACHMENTS) {
      setErrors([`You can attach up to ${MAX_ATTACHMENTS} files.`])
      return false
    }
    const next = [...attachmentsRef.current, attachment]
    attachmentsRef.current = next
    setAttachments(next)
    setErrors([])
    return true
  }, [])

  const addFiles = useCallback((fileList) => {
    const { accepted, errors: nextErrors } = validateAttachments(
      attachmentsRef.current,
      fileList,
    )
    setErrors(nextErrors)
    if (accepted.length === 0) return
    const next = [...attachmentsRef.current, ...accepted]
    attachmentsRef.current = next
    setAttachments(next)
  }, [])

  const removeAttachment = useCallback((id) => {
    const target = attachmentsRef.current.find((attachment) => attachment.id === id)
    if (target) revokeAttachmentPreview(target)
    const next = attachmentsRef.current.filter((attachment) => attachment.id !== id)
    attachmentsRef.current = next
    setAttachments(next)
    setErrors([])
  }, [])

  const clear = useCallback(() => {
    // Preview URLs move with the sent message so transcript thumbnails stay valid.
    attachmentsRef.current = []
    setAttachments([])
    setErrors([])
  }, [])

  return { attachments, errors, addFiles, addAttachment, removeAttachment, clear }
}
