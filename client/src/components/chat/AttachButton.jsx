import { useRef } from 'react'
import { Plus } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { ACCEPTED_FILE_INPUT } from '@/constants/chat'

export function AttachButton({ disabled, onFiles, className }) {
  const inputRef = useRef(null)

  return (
    <>
      <Button
        type="button"
        variant="ghost"
        size="icon"
        className={className}
        disabled={disabled}
        aria-label="Attach files"
        onClick={() => inputRef.current?.click()}
      >
        <Plus />
      </Button>
      <input
        ref={inputRef}
        type="file"
        multiple
        accept={ACCEPTED_FILE_INPUT}
        className="hidden"
        tabIndex={-1}
        onChange={(event) => {
          const { files } = event.target
          if (files?.length) onFiles(files)
          event.target.value = ''
        }}
      />
    </>
  )
}
