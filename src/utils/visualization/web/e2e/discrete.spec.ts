import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'

for (const domain of [
  { id: 'dag', card: 'DAG / Graph', options: { y_reward: 3 }, terminal: 'X' },
  { id: 'sequence', card: 'Sequence Generation', options: { target: 'AB', target_reward: 4 }, terminal: 'AB' },
  { id: 'custom', card: 'Custom Domain', options: { blue_reward: 2 }, terminal: 'blue' },
]) {
  test(`${domain.id} configuration, histogram and batch export`, async ({ page }) => {
    const sessionId = `session-${domain.id}`
    const batch = { batch_id: 'b1', session_id: sessionId, domain: domain.id,
      samples: [{ id: 'b1_1', terminal: domain.terminal, total_reward: 1, states: ['start', domain.terminal], actions: [1] }],
      distribution: { count: 1, rows: [{ terminal: domain.terminal, reward: 1, count: 1, frequency: 1, target: 0.25 }] } }
    let started = false
    await page.route('**/health', route => route.fulfill({ json: { status: 'ok' } }))
    await page.route('**/api/**', async route => {
      const path = new URL(route.request().url()).pathname
      let json: unknown = {}
      if (path.endsWith('/training/start')) {
        const body = route.request().postDataJSON()
        expect(body.domain_type).toBe(domain.id)
        expect(body.domain_config).toEqual(domain.options)
        started = true
        json = { status: 'started', session_id: sessionId }
      } else if (path.endsWith('/training/state')) {
        json = { has_session: started, session_id: sessionId, domain: { domain_type: domain.id },
          is_training: false, current_iteration: 1, objective: 'TRAJECTORY_BALANCE' }
      } else if (path.endsWith('/discrete/generate')) {
        expect(route.request().postDataJSON()).toEqual({ count: 1, session_id: sessionId })
        json = batch
      }
      return route.fulfill({ json })
    })
    await page.goto('/')
    await page.getByRole('button', { name: new RegExp(domain.card) }).first().click()
    await page.getByRole('button', { name: 'Continue to Training' }).click()
    await page.getByRole('button', { name: 'Start Training' }).click()
    await expect.poll(() => started).toBe(true)
    await page.getByRole('button', { name: 'Candidates', exact: true }).click()
    await page.getByRole('spinbutton', { name: 'Samples' }).fill('1')
    await page.getByRole('button', { name: 'Generate samples' }).click()
    await expect(page.getByRole('row', { name: new RegExp(domain.terminal) })).toContainText('100.0%')
    const downloaded = page.waitForEvent('download')
    await page.getByRole('button', { name: 'Export batch JSON' }).click()
    const file = await downloaded
    expect(file.suggestedFilename()).toBe(`${domain.id}-b1.json`)
    expect(JSON.parse(await readFile((await file.path())!, 'utf8'))).toEqual(batch)
  })
}
