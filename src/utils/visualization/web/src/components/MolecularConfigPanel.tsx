interface Props {
  config: Record<string, unknown>
  onConfigChange: (config: Record<string, unknown>) => void
  onValidationChange: (valid: boolean) => void
}

const scoringOptions = [
  { id: 'combined', label: 'Combined reward', description: 'Geometric mean of QED, synthesis accessibility, LogP and molecular-weight scores, with weights 0.4, 0.3, 0.2 and 0.1.' },
  { id: 'multi_objective', label: 'Multi-Objective', description: 'Train with sampled preferences. Set the weight of each objective when generating molecules.' },
]

export function MolecularConfigPanel({ config, onConfigChange, onValidationChange }: Props) {
  const fragmentLimit = config.max_fragments ?? 8
  const scoring = config.scoring_function ?? 'combined'

  const update = (changes: Record<string, unknown>) => {
    const next = { method: 'de_novo', scoring_function: scoring, max_fragments: fragmentLimit, ...config, ...changes }
    const limit = next.max_fragments
    onConfigChange(next)
    onValidationChange(typeof limit === 'number' && Number.isInteger(limit) && limit >= 2 && limit <= 15)
  }

  return (
    <section className="space-y-5">
      <h2 className="text-lg font-semibold">Fragment-based molecular generation</h2>
      <label className="block text-sm">Maximum fragments
        <input className="ml-3 w-20 rounded bg-dark-card p-2" type="number" min={2} max={15}
          value={String(fragmentLimit)} onChange={e => update({ max_fragments: e.target.value === '' ? '' : e.target.valueAsNumber })} />
      </label>
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={config.use_brics_labels === true}
          onChange={e => update({ use_brics_labels: e.target.checked })} />
        Include BRICS attachment labels in the state features
      </label>
      <fieldset>
        <legend className="mb-2 text-sm font-medium">Scoring function</legend>
        <div className="grid gap-2 md:grid-cols-2">
          {scoringOptions.map(option => (
            <button type="button" key={option.id} aria-pressed={scoring === option.id}
              className={`rounded-lg border p-3 text-left ${scoring === option.id ? 'border-neon-green' : 'border-dark-border'}`}
              onClick={() => update({ scoring_function: option.id })}>
              <span className="block font-medium">{option.label}</span>
              <span className="text-xs text-muted-foreground">{option.description}</span>
            </button>
          ))}
        </div>
      </fieldset>
      <p className="text-xs text-muted-foreground">
        This adapter assembles fragments from an empty molecule. Seed editing, scaffold hopping,
        fragment linking, atom filters and property constraints require a different construction or reward implementation.
        Target-specific docking also requires a fitted proxy or a receptor and docking tools.
      </p>
    </section>
  )
}
