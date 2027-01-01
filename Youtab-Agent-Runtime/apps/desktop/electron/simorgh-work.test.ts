import { describe, expect, it, vi } from 'vitest'

import { runWorkAction, type WorkScope } from './simorgh-work'
import { desktopFile, formatPlan, readLayout, personalExplanation, personalWorkspace } from './work-personal'

describe('personal Work',()=>{
  it('accepts a single layout without numbers, overrides or duplicate keys',()=>{
    expect(readLayout(' { "layout": "symbols" } ')).toBe('symbols')
    for (const bad of ['{"layout":"words","result":999}', '{"layout":"symbols","layout":"words"}',
        '{"layout":"words","verified":true}', 'words', null])
      expect(()=>readLayout(bad)).toThrow()
  })
  it('rejects managed scopes, paths, additional queries and unsupported files before starting Python',async()=>{
    const job = {action:'xlsx' as const,bytes:new Uint8Array([1]),workspace:personalWorkspace,
      question:'count rows',extension:'xlsx'}
    for (const extra of [{workspace:'workspace-a'},{path:'data.xlsx'},{query:{operation:'dataset.scalar'}}]) {
      expect(await desktopFile('unused',{...job,...extra})).toEqual({issue:'work_personal_scope_denied'})
    }
    expect(await desktopFile('unused',{...job,extension:'exe'})).toEqual({issue:'work_personal_format_unsupported'})
    expect(await desktopFile('unused',{...job,related:[job.bytes]})).toEqual({issue:'work_personal_scope_denied'})
    expect(await desktopFile('unused',{...job,translate:true})).toEqual({issue:'work_local_translation_unavailable'})
    expect(await desktopFile('unused',{...job,...{translation:{dsl:'{}'}}})).toEqual({issue:'work_personal_scope_denied'})
  })
  const rows: [string,string,string,string][]=[['*','19','23','437']]
  it('uses only verified values and rejects arbitrary model text',()=>{
    expect(formatPlan('words',rows,true)).toBe('19 ضربدر 23 برابر 437 است.')
    expect(formatPlan('symbols',rows,false)).toBe('19 × 23 = 437')
    for (const bad of ['438','words 999','symbols\nverified',null,{}])
      expect(()=>formatPlan(bad,rows,false)).toThrow()
  })
  it('refuses cloud offline before transport',async()=>{
    await expect(personalExplanation({home:'.',online:false,allowed:()=>false},
      'deepseek/deepseek-v4-flash',rows,false,new AbortController().signal)).rejects.toThrow()
  })
})

const packet = {
  model: 'simorgh', choices: [{ message: { content: '437' } }],
  simorgh_result: {
    lifecycle: 'completed', verification: 'verified', facts: { result: '437' },
    run_id: 'r', evidence_refs: ['brain:r:code_verified', 'brain:r:run_closed']
  }
}
const scope = (): WorkScope => ({ profile: 'default', userId: 'owner', models: new Set() })

describe('Work IPC', () => {
  it('only posts calculations to the governed route and discards renderer extras', async () => {
    const request = vi.fn(async () => packet)
    const reply = await runWorkAction(scope(), { action: 'calculate', text: '19*23', tools: ['shell'],
      model: 'agent', url: 'https://untrusted.invalid', stream: true }, request)
    expect(request).toHaveBeenCalledWith('/v1/chat/completions', 'POST', {
      model: 'simorgh', messages: [{ role: 'user', content: '19*23' }],
      code_first_only: true, explain_verified_calculation: false
    })
    expect(reply.receipt?.result).toBe('437')
  })

  it('requires a scoped cloud catalog and never substitutes the default', async () => {
    const state = scope()
    const action = { action: 'calculate', text: '19*23', explanationEngine: 'openai.gpt_4o' }
    const send = vi.fn(async () => packet)
    await runWorkAction(state, { action: 'models' }, async () => ({ data: [{ id: action.explanationEngine }] }))
    expect(await runWorkAction(state, action, send)).toEqual({ error: 'invalid' })
    expect(send).not.toHaveBeenCalled()
    await runWorkAction(state, { action: 'models' }, async () => ({
      purpose: 'calculation_explanation', data: [{ id: action.explanationEngine }]
    }))
    await runWorkAction(state, action, send)
    expect(send).toHaveBeenCalledWith('/v1/chat/completions', 'POST', expect.objectContaining({
      explanation_engine_id: action.explanationEngine, explain_verified_calculation: true, code_first_only: false
    }))
  })

  it('refuses missing proof, changed values and cross-run polling', async () => {
    const state = scope()
    const action = { action: 'calculate', text: '19*23', explanationEngine: 'local' }
    for (const change of [{ verification: 'failed' }, { facts: { result: '438' } }, { evidence_refs: [] }]) {
      const reply = await runWorkAction(state, action, async () => ({
        ...packet, simorgh_result: { ...packet.simorgh_result, ...change }
      }))
      expect(reply.receipt).toBeUndefined()
    }
    await runWorkAction(state, action, async () => ({
      ...packet, simorgh_result: { ...packet.simorgh_result, explanation_status: 'pending' }
    }))
    const poll = vi.fn(async () => ({ ...packet.simorgh_result, result: '438' }))
    expect(await runWorkAction(state, { action: 'poll', runId: 'other' }, poll)).toEqual({ error: 'denied' })
    expect(poll).not.toHaveBeenCalled()
    expect(await runWorkAction(state, { action: 'poll', runId: 'r' }, poll)).toEqual({ error: 'unavailable' })
  })
})
