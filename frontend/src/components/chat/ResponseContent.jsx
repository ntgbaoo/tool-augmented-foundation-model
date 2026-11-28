import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { ASSISTANT_BODY_CLASS } from '@/components/chat/typography'
import { cn } from '@/utils'

const markdownComponents = {
  h1: ({ children }) => (
    <h1 className="mt-5 mb-2 text-[1.35rem] font-semibold tracking-[-0.02em] first:mt-0">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="mt-5 mb-2 text-[1.2rem] font-semibold tracking-[-0.02em] first:mt-0">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="mt-4 mb-2 text-lg font-semibold first:mt-0">{children}</h3>
  ),
  h4: ({ children }) => (
    <h4 className="mt-4 mb-2 text-base font-semibold first:mt-0">{children}</h4>
  ),
  p: ({ children }) => (
    <p className="mb-4 leading-[1.75] last:mb-0">{children}</p>
  ),
  strong: ({ children }) => (
    <strong className="font-semibold text-white">{children}</strong>
  ),
  em: ({ children }) => <em className="italic">{children}</em>,
  ul: ({ children }) => (
    <ul className="my-3 list-disc space-y-1.5 pl-6 marker:text-zinc-400">
      {children}
    </ul>
  ),
  ol: ({ children }) => (
    <ol className="my-3 list-decimal space-y-1.5 pl-6 marker:text-zinc-400">
      {children}
    </ol>
  ),
  li: ({ children }) => <li className="leading-[1.75] pl-1">{children}</li>,
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="underline underline-offset-4"
    >
      {children}
    </a>
  ),
  img: ({ src, alt }) => (
    <img src={src} alt={alt ?? ''} className="max-w-full rounded" />
  ),
  blockquote: ({ children }) => (
    <blockquote className="my-3 border-l-2 border-zinc-600 pl-4 text-zinc-300">
      {children}
    </blockquote>
  ),
  hr: () => <hr className="my-5 border-border" />,
  pre: ({ children }) => (
    <pre className="mb-4 overflow-x-auto rounded-xl bg-muted p-3 font-mono text-sm [&>code]:bg-transparent [&>code]:p-0 [&>code]:text-sm">
      {children}
    </pre>
  ),
  code: ({ className, children }) => (
    <code
      className={cn(
        'rounded-md bg-muted px-1.5 py-0.5 font-mono text-[0.85em]',
        className,
      )}
    >
      {children}
    </code>
  ),
  table: ({ children }) => (
    <div className="mb-4 overflow-x-auto">
      <table className="w-full border-collapse text-left text-sm">{children}</table>
    </div>
  ),
  th: ({ children }) => (
    <th className="border border-border bg-muted px-3 py-1.5 font-medium">
      {children}
    </th>
  ),
  td: ({ children }) => (
    <td className="border border-border px-3 py-1.5">{children}</td>
  ),
}

export function ResponseContent({ content, animate = false }) {
  return (
    <div className={cn(ASSISTANT_BODY_CLASS, animate && 'animate-response-enter')}>
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
        {content}
      </ReactMarkdown>
    </div>
  )
}
