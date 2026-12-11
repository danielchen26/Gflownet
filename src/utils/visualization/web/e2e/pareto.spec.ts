import { expect, test } from '@playwright/test'

test('molecular setup and both Pareto panels use the session schema and generated batch', async ({ page }) => {
  // The corresponding Julia HTTP tests exercise the real sampler and scoring.
  const names = ['qed', 'sa_norm', 'logp_score', 'mw_score', 'fixture']
  const front = {
    session_id: 'molecular-session', preference_conditioned: true, objective_names: names,
    hypervolume_axes: names.slice(0, 2), hypervolume_reference: [0, 0],
    hypervolume: 0, points: [], objective_ranges: {},
  }
  const objectives = { qed: 0.8, sa_norm: 0.6, logp_score: 0.4, mw_score: 0.7, fixture: 0.5 }
  const sample = { id: 'generated-1', smiles: 'CO', objectives, is_pareto_optimal: true, reward: 0.6 }
  const preferences = { qed: 0, sa_norm: 1, logp_score: 0, mw_score: 0, fixture: 0 }
  let started = false
  let requests = 0
  let failGeneration = false
  await page.route('**/health', route => route.fulfill({ json: { status: 'ok' } }))
  await page.route('**/api/**', async route => {
    const pathname = new URL(route.request().url()).pathname
    let json: unknown = {}
    if (pathname.endsWith('/training/start')) {
      const config = route.request().postDataJSON()
      expect(config.domain_type).toBe('molecule')
      expect(config.domain_config.scoring_function).toBe('multi_objective')
      expect(config.domain_config.max_fragments).toBe(3)
      expect(config.domain_config.use_brics_labels).toBe(true)
      expect(config.objective).toBe('MULTI_OBJECTIVE_TB')
      started = true
      json = { session_id: front.session_id, status: 'started' }
    } else if (pathname.endsWith('/training/state')) {
      json = { has_session: started, is_training: false, current_iteration: 0,
        domain: { domain_type: 'molecule' }, preference_conditioned: true, objective: 'MULTI_OBJECTIVE_TB' }
    } else if (pathname.endsWith('/pareto-front')) {
      json = front
    } else if (pathname.endsWith('/generate-pareto')) {
      const body = route.request().postDataJSON()
      expect(body).toEqual({ preferences, n_molecules: 20, session_id: front.session_id })
      requests++
      if (failGeneration) return route.fulfill({ status: 500, json: { error: 'Generation failed: fixture scorer unavailable' } })
      json = { ...front, status: 'partial', generated: 1, requested: 20, unattempted: 18,
        failures: { 'fixture budget exhausted': 1 }, molecules: [sample], pareto_front: [sample],
        preferences_used: preferences, hypervolume: 0.48 }
    }
    await route.fulfill({ json })
  })
  await page.goto('/')
  await page.getByRole('button', { name: /Molecular Generation/i }).first().click()
  await page.getByRole('spinbutton', { name: 'Maximum fragments' }).fill('1')
  await expect(page.getByRole('button', { name: 'Continue to Training' })).toBeDisabled()
  await page.getByRole('spinbutton', { name: 'Maximum fragments' }).fill('3')
  await page.getByRole('checkbox', { name: /BRICS/ }).check()
  await page.getByRole('button', { name: /Multi-Objective/i }).click()
  await page.getByRole('button', { name: 'Continue to Training' }).click()
  await page.getByRole('button', { name: 'Start Training' }).click()
  await expect.poll(() => started).toBe(true)

  for (const panel of ['train', 'toolkit']) {
    if (panel === 'toolkit') {
      await page.getByRole('button', { name: 'Toolkit', exact: true }).click()
      await page.getByRole('button', { name: /Pareto/ }).click()
    }
    await expect(page.getByRole('slider', { name: 'fixture' })).toHaveValue('0.2')
    await page.getByRole('slider', { name: 'SA', exact: true }).press('End')
    await page.getByRole('button', { name: 'Generate 20 Molecules' }).click()
    await expect(page.getByText('Generated 1 of 20.', { exact: false })).toBeVisible()
    await expect(page.getByText(/sa_norm 1.00/)).toBeVisible()
    await expect(page.getByText('fixture budget exhausted (1)')).toBeVisible()
    await expect(page.getByText('1 optimal / 1 total')).toBeVisible()
    await expect(page.getByRole('combobox', { name: 'X objective' })).toHaveValue('qed')
    await expect(page.getByRole('combobox', { name: 'Y objective' })).toHaveValue('sa_norm')
    await expect(page.getByText(/qed × sa_norm hypervolume from \(0, 0\): 0.4800/)).toBeVisible()
    await page.getByText('Generated molecules (1)').click()
    await expect(page.getByText('CO', { exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Show training samples' }).click()
    await expect(page.getByText('0 optimal / 0 total')).toBeVisible()
    if (panel === 'toolkit') {
      failGeneration = true
      await page.getByRole('button', { name: 'Generate 20 Molecules' }).click()
      await expect(page.getByRole('alert')).toContainText('fixture scorer unavailable')
      await expect(page.getByText('Generated molecules (1)')).toHaveCount(0)
    }
  }
  expect(requests).toBe(3)
})
