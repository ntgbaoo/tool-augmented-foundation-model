import { AttachmentChips } from '@/components/chat/AttachmentChips'
import { MessageImages } from '@/components/chat/MessageImages'
import { MEDIA_KINDS } from '@/constants/chat'

export function UserMessage({ message }) {
  const fileAttachments = message.attachments?.filter(
    (attachment) => attachment.kind !== MEDIA_KINDS.IMAGE,
  )

  return (
    <div className="flex flex-col items-end gap-2">
      <MessageImages attachments={message.attachments} />
      <AttachmentChips attachments={fileAttachments} className="justify-end" />
      <div className="max-w-[70%] rounded-3xl bg-[#1e4e9c] px-[18px] py-2.5 text-white">
        <p className="text-[15px] leading-[1.5] font-normal tracking-[-0.01em] break-words whitespace-pre-wrap">
          {message.text}
        </p>
      </div>
    </div>
  )
}
