// Fixed operations only. The renderer cannot supply a URL, bearer, tools or a provider request.
export interface WorkScope {
  userId: string
  profile: string
  models: Set<string>
  active?: { runId: string; result: string }
}

const engineId = /^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,254}$/
const runId = /^[a-zA-Z0-9_-]{1,128}$/
const statuses = new Set(['queued', 'pending', 'completed', 'unavailable', 'capacity_exceeded', 'cancelled'])

function receipt(packet: any, previous?: WorkScope['active']) {
  const view = previous ? packet : packet?.simorgh_result
  const id = view?.run_id
  const value = previous ? packet?.result : packet?.choices?.[0]?.message?.content
  if (typeof id !== 'string' || !runId.test(id) || typeof value !== 'string' || !value ||
      view.verification !== 'verified' || !Array.isArray(view.evidence_refs) ||
      !view.evidence_refs.includes(`brain:${id}:code_verified`) ||
      !view.evidence_refs.includes(`brain:${id}:run_closed`)) return
  if (previous) {
    if (previous.runId !== id || previous.result !== value) return
  } else {
    const facts = view.facts
    const answer = facts?.rate_unit === 'percent' ? facts.result + '%' : facts?.result
    if (view.lifecycle !== 'completed' || packet.model !== 'simorgh' || value !== answer) return
  }
  const status = statuses.has(view.explanation_status) ? view.explanation_status : undefined
  return {
    runId: id, result: value, verification: 'verified', status,
    explanation: status === 'completed' && typeof view.explanation === 'string' ? view.explanation : undefined,
    retryAfter: status === 'capacity_exceeded' && Number.isSafeInteger(view.retry_after_seconds)
      ? view.retry_after_seconds : undefined
  }
}

export async function runWorkAction(
  scope: WorkScope, payload: any, request: (path: string, method: string, body?: unknown) => Promise<any>
) {
  if (payload.action === 'models') {
    const response = await request('/v1/models?explanation_only=true', 'GET')
    scope.models.clear()
    // Older Gateways ignore unknown query parameters and return the full catalog.
    if (response?.purpose === 'calculation_explanation' && Array.isArray(response.data)) {
      for (const row of response.data) {
        if (typeof row?.id === 'string' && engineId.test(row.id) && row.id !== 'simorgh' && row.id !== 'local') {
          scope.models.add(row.id)
        }
      }
    }
    return { models: [...scope.models] }
  }
  const url = '/v1/chat/completions'
  if (payload.action === 'calculate') {
    const engine = payload.explanationEngine
    if (typeof payload.text !== 'string' || !payload.text.trim() || payload.text.length > 4096 ||
        (engine !== undefined && engine !== 'local' && !scope.models.has(engine))) return { error: 'invalid' }
    const packet = await request(url, 'POST', {
      model: 'simorgh', messages: [{ role: 'user', content: payload.text.trim() }],
      code_first_only: !engine, explain_verified_calculation: Boolean(engine),
      ...(engine && { explanation_engine_id: engine })
    })
    const verified = receipt(packet)
    if (!verified) return { error: 'unavailable' }
    scope.active = verified.status === 'queued' || verified.status === 'pending'
      ? { runId: verified.runId, result: verified.result } : undefined
    return { receipt: verified }
  }
  const active = scope.active
  if (!active || payload.runId !== active.runId || !['poll', 'cancel'].includes(payload.action)) {
    return { error: 'denied' }
  }
  const packet = await request(`${url}/${active.runId}/explanation`, payload.action === 'cancel' ? 'DELETE' : 'GET')
  const verified = receipt(packet, active)
  if (!verified || scope.active !== active) return { error: 'unavailable' }
  if (verified.status !== 'pending' && verified.status !== 'queued') scope.active = undefined
  return { receipt: verified }
}
