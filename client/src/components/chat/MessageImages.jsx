import { MEDIA_KINDS } from '@/constants/chat'

export function MessageImages({ attachments }) {
  const images = attachments?.filter(
    (attachment) => attachment.kind === MEDIA_KINDS.IMAGE,
  )
  if (!images?.length) return null

  return (
    <ul className="flex flex-wrap justify-end gap-2">
      {images.map((image) => (
        <li key={image.id}>
          <img
            src={image.previewUrl}
            alt={image.name}
            className="size-24 rounded-2xl object-cover"
          />
        </li>
      ))}
    </ul>
  )
}
