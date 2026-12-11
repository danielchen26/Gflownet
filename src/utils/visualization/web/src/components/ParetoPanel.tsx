import { useCallback, useEffect, useRef, useState } from 'react'
import { molecularApi, ParetoFrontResponse, ParetoGenerateResponse } from '../services/api'
import ParetoFrontExplorer from './ParetoFrontExplorer'
import PreferenceSliders from './PreferenceSliders'

/** Both dashboard entry points use the objective IDs reported by the active session. */
export default function ParetoPanel({ compact = false }: { compact?: boolean }) {
  const [front, setFront] = useState<ParetoFrontResponse | null>(null)
  const [batch, setBatch] = useState<ParetoGenerateResponse | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const revision = useRef(0)
  const refresh = useCallback(async () => {
    const id = ++revision.current
    setLoading(true)
    try {
      const result = await molecularApi.getParetoFront()
      if (id !== revision.current) return
      setFront(result)
      setBatch(previous => previous?.session_id === result.session_id ? previous : null)
      setError('')
    } catch {
      if (id === revision.current) setError('Could not load the current session’s Pareto front.')
    } finally {
      if (id === revision.current) setLoading(false)
    }
  }, [])
  useEffect(() => {
    refresh()
    const timer = setInterval(refresh, 15000)
    return () => { clearInterval(timer); revision.current++ }
  }, [refresh])

  if (error) return <div role="alert">{error} <button onClick={refresh}>Retry</button></div>
  if (!front) return <div>Loading objectives…</div>
  const generated = batch && batch.session_id === front.session_id ? batch : null
  const chart: ParetoFrontResponse = generated ? { ...front, ...generated, points: generated.molecules } : front
  return (
    <div>
      {front.preference_conditioned && front.session_id && (
        <PreferenceSliders key={front.session_id} sessionId={front.session_id} compact={compact}
          objectives={front.objective_names} onGenerate={setBatch} />
      )}
      {generated && (
        <div role="status" className="p-3 text-sm">
          Generated {generated.generated} of {generated.requested}.
          {' '}Weights: {Object.entries(generated.preferences_used).map(([id, w]) => id + ' ' + w.toFixed(2)).join(', ')}.
          {Object.entries(generated.failures).map(([reason, count]) => <p key={reason}>{reason} ({count})</p>)}
          {generated.unattempted > 0 && <p>{generated.unattempted} unattempted.</p>}
          <details>
            <summary>Generated molecules ({generated.generated})</summary>
            <ul>{generated.molecules.map(point => (
              <li key={point.id}><code>{point.smiles}</code> · reward {point.reward.toFixed(3)}</li>
            ))}</ul>
          </details>
          <button className="ml-2 underline" onClick={() => setBatch(null)}>Show training samples</button>
        </div>
      )}
      <ParetoFrontExplorer key={front.session_id} data={chart} onRefresh={refresh} loading={loading} />
    </div>
  )
}
