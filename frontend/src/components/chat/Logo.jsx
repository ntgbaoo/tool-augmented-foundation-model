import { cn } from '@/utils'

const SIZE_CLASS = {
  sm: 'size-8',
  md: 'size-12',
  lg: 'size-16',
}

export function Logo({ size = 'md', className }) {
  return (
    <img
      src={`${import.meta.env.BASE_URL}logo.png`}
      alt="Logo"
      className={cn('object-contain', SIZE_CLASS[size] ?? SIZE_CLASS.md, className)}
    />
  )
}
