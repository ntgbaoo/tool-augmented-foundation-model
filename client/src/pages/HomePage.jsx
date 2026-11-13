import { useHealth } from '@/hooks/useHealth'

export default function HomePage() {
  const { status, error } = useHealth()

  return (
    <main className="flex min-h-svh flex-col items-center justify-center gap-2 p-6">
      <h1 className="text-2xl font-medium">Tool-augmented model</h1>
      <p>API health: {status}</p>
      {error ? <p>{error}</p> : null}
    </main>
  )
}
