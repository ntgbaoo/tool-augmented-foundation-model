import { useCallback, useEffect, useRef, useState } from 'react'
import { recorderMimeType } from '@/utils/attachments'

export function useVoiceRecorder({ onRecorded, disabled = false } = {}) {
  const [isRecording, setIsRecording] = useState(false)
  const [isProcessing, setIsProcessing] = useState(false)
  const [error, setError] = useState(null)
  const recorderRef = useRef(null)
  const chunksRef = useRef([])
  const streamRef = useRef(null)
  const onRecordedRef = useRef(onRecorded)
  const isMountedRef = useRef(true)
  const processingRef = useRef(false)

  useEffect(() => {
    onRecordedRef.current = onRecorded
  }, [onRecorded])

  const releaseStream = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
  }, [])

  useEffect(() => {
    isMountedRef.current = true
    return () => {
      isMountedRef.current = false
      const recorder = recorderRef.current
      recorderRef.current = null
      if (recorder && recorder.state !== 'inactive') {
        try {
          recorder.stop()
        } catch {
          // Unmount can race with an already-stopped recorder.
        }
      }
      streamRef.current?.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }
  }, [])

  const start = useCallback(async () => {
    if (disabled || typeof MediaRecorder === 'undefined') {
      setError('Voice recording is not supported in this browser.')
      return
    }

    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      if (!isMountedRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }

      streamRef.current = stream
      chunksRef.current = []
      const mimeType = recorderMimeType()
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream)

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) chunksRef.current.push(event.data)
      }
      recorder.onerror = () => {
        setError('Could not record audio. Please try again.')
        releaseStream()
        recorderRef.current = null
        processingRef.current = false
        setIsRecording(false)
        setIsProcessing(false)
      }

      recorderRef.current = recorder
      try {
        recorder.start(250)
      } catch {
        recorder.start()
      }
      setIsRecording(true)
    } catch {
      releaseStream()
      setError('Microphone access was denied.')
      setIsRecording(false)
    }
  }, [disabled, releaseStream])

  const stop = useCallback(() => {
    const recorder = recorderRef.current
    if (!recorder || recorder.state === 'inactive') {
      if (!processingRef.current) setIsRecording(false)
      return Promise.resolve()
    }

    processingRef.current = true
    setIsProcessing(true)

    let resolveStopped = () => {}
    const stopped = new Promise((resolve) => {
      resolveStopped = resolve
    })

    const finish = () => {
      processingRef.current = false
      if (isMountedRef.current) {
        setIsRecording(false)
        setIsProcessing(false)
      }
      resolveStopped()
    }

    recorder.onstop = async () => {
      const type = recorder.mimeType || recorderMimeType() || 'audio/webm'
      const blob = new Blob(chunksRef.current, { type })
      chunksRef.current = []
      recorderRef.current = null
      releaseStream()
      try {
        if (isMountedRef.current) await onRecordedRef.current?.(blob)
      } catch {
        // The page handler records its own error; recording state still has to clear.
      } finally {
        finish()
      }
    }

    try {
      if (typeof recorder.requestData === 'function' && recorder.state === 'recording') {
        recorder.requestData()
      }
      recorder.stop()
    } catch {
      finish()
      if (isMountedRef.current) {
        setError('Could not stop the recording. Please try again.')
      }
    }

    return stopped
  }, [releaseStream])

  const toggle = useCallback(() => {
    if (isRecording) {
      stop()
      return
    }
    if (disabled) return
    start()
  }, [disabled, isRecording, start, stop])

  return { isRecording, isProcessing, error, toggle }
}
