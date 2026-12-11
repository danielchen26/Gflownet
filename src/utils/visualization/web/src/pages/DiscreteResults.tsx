import { useState } from 'react'
import { api, type DiscreteBatch } from '../services/api'

export function DiscreteResults({ sessionId }: { sessionId?: string }) {
  const [batch, setBatch] = useState<DiscreteBatch | null>(null)
  const [count, setCount] = useState(64)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const generate = async () => {
    if (!sessionId) return
    setBusy(true)
    setError('')
    try {
      setBatch(await api.discrete.generate(count, sessionId))
    } catch (err: any) {
      setError(err.response?.data?.error ?? err.message)
    } finally {
      setBusy(false)
    }
  }
  const download = () => {
    if (!batch) return
    const url = URL.createObjectURL(new Blob([JSON.stringify(batch, null, 2)], { type: 'application/json' }))
    const link = document.createElement('a')
    link.href = url
    link.download = `${batch.domain}-${batch.batch_id}.json`
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return <section className="space-y-5 max-w-4xl">
    <h2 className="text-2xl font-semibold">Generated outcomes</h2>
    <div className="flex flex-wrap gap-4 items-end">
      <label className="flex flex-col gap-1">Samples
        <input type="number" min="1" max="1000" value={count} onChange={e => setCount(Number(e.target.value))}
          className="bg-dark-card border border-dark-border rounded px-3 py-1" />
      </label>
      <button onClick={generate} disabled={busy || !sessionId || !Number.isInteger(count) || count < 1 || count > 1000}
        className="rounded px-3 py-1 bg-neon-purple/40 disabled:opacity-50">{busy ? 'Generating…' : 'Generate samples'}</button>
      {batch && <button onClick={download} className="rounded px-3 py-1 border border-dark-border">Export batch JSON</button>}
    </div>
    {error && <p role="alert" className="text-red-400">{error}</p>}
    {batch && <table className="w-full text-left border-separate border-spacing-y-2 tabular-nums">
      <caption className="text-left mb-2">{batch.distribution.count} samples · {batch.domain}</caption>
      <thead><tr><th>Outcome</th><th>Reward</th><th>Count</th><th>Sample frequency</th><th>Reward target</th></tr></thead>
      <tbody>{batch.distribution.rows.map(row => <tr key={row.terminal}>
        <td>{row.terminal}</td><td>{row.reward}</td><td>{row.count}</td>
        <td><span>{(100 * row.frequency).toFixed(1)}%</span>
          <div aria-hidden="true" className="h-1 w-28 bg-dark-card"><div className="h-full bg-neon-blue" style={{ width: `${100 * row.frequency}%` }} /></div></td>
        <td>{(100 * row.target).toFixed(1)}%</td>
      </tr>)}</tbody>
    </table>}
  </section>
}
