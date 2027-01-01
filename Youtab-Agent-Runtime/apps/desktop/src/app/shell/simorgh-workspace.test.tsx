import { MemoryRouter } from 'react-router-dom'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { WorkAction, WorkReply } from '@/store/work-surface'

import { SimorghWorkspace, forecastIssue, workClock } from './simorgh-workspace'

it('explains only missing profit and loss inputs in the question language', () => {
  const issue = 'work_forecast_map_required_period_revenue_costs'
  const message = forecastIssue(issue, 'سود و زیان را پیش‌بینی کن')
  expect(message).toContain('دوره، درآمد، هزینه')
  expect(message).not.toContain('ارز')
  expect(forecastIssue(issue, 'Forecast profit and loss')).toContain('No forecast made')
  expect(forecastIssue(issue, 'Voorspel winst en verlies')).toContain('omzet')
  expect(forecastIssue(issue + '_other', 'Forecast profit and loss')).toBeUndefined()
  expect(forecastIssue('work_clarify_sheet_and_column','جمع ساعات')).toContain('کدام برگه')
  expect(forecastIssue('work_clarify_currency','Wat is de omzet?')).toContain('Welke valuta')
  expect(forecastIssue('work_clarify_intent_mismatch','Sum the hours')).toContain('Nothing was calculated')
})

it('answers only complete local clock intents without a provider or a fabricated receipt',()=>{
  const now=new Date(2026,6,9,10,5)
  for(const q of ['امروز چه تاریخی است؟',"What is today's date?",'Welke datum is het vandaag?'])
    expect(workClock(q,now)).toEqual({intent:'date',value:'2026-07-09'})
  for(const q of ['ساعت چند است؟','what time is it?','Hoe laat is het?'])
    expect(workClock(q,now)).toEqual({intent:'time',value:now.toTimeString()})
  expect(workClock('what time is it in London?',now)).toBeUndefined()
})

vi.mock('@/store/projects', async () => {
  const { atom } = await import('nanostores')
  return {
    ...await vi.importActual<typeof import('@/store/projects')>('@/store/projects'),
    $projectTree: atom([{ id: 'p_a', label: 'Customer A', path: '/customer-a' }]),
    openProjectAddFolder: vi.fn(),
    openProjectCreate: vi.fn()
  }
})

const saved = Object.getOwnPropertyDescriptor(window, 'youtabDesktop')
const work = vi.fn(async (action: WorkAction): Promise<WorkReply> => {
  if (action.action === 'readWorkspaces') return {workspaces:[{id:'workspace-a', name:'Local'}]}
  if (action.action === 'models') return { models: ['openai.gpt_4o'] }
  if (action.action === 'calculate') {
    return { receipt: { runId: 'run', result: '437', verification: 'verified',
      status: action.explanationEngine ? 'pending' : undefined } }
  }
  if (action.action === 'poll') return { error: 'unavailable' }
  return {}
})
beforeEach(() => {
  // Radix mirrors the control size into its form input. jsdom has no layout observer.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  work.mockClear()
  Object.defineProperty(window, 'youtabDesktop', { configurable: true, value: { simorghWork: work } })
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  if (saved) Object.defineProperty(window, 'youtabDesktop', saved)
  else Reflect.deleteProperty(window, 'youtabDesktop')
})

function typeText(el:HTMLElement,value:string){el.textContent=value;fireEvent.input(el)}
const calculate = () => {
  typeText(screen.getByRole('textbox'), '19*23')
  fireEvent.submit(screen.getByRole("textbox").closest("form")!)
}

describe('Simorgh Work isolation', () => {
  it('restores personal answers without resubmitting files or calling an engine', async () => {
    work.mockResolvedValueOnce({personal:true, active:'previous',history:[{id:'previous',
      entries:[{question:'saved question',receipt:{verification:'verified',runId:'past',result:'732'}}]}]})
    render(<MemoryRouter><SimorghWorkspace profile="default" /></MemoryRouter>)
    expect(await screen.findByText('732')).toBeTruthy()
    expect(screen.getByRole('textbox').textContent).toBe('')
    expect(work.mock.calls.map(([p])=>p.action)).toEqual(['open'])
  })
  it('exports the displayed calculation and its bound proof, without the next draft', async () => {
    const save = vi.fn(async () => ({status:'cancelled'}))
    Object.assign(window.youtabDesktop!, {exportContent:save})
    const {container} = render(<MemoryRouter><SimorghWorkspace profile="default" /></MemoryRouter>)
    calculate()
    await screen.findByText('437')
    typeText(screen.getByRole('textbox'),'unsubmitted')
    fireEvent.click(container.querySelector('[data-slot="download-actions"] button')!)
    await waitFor(()=>expect(save).toHaveBeenCalledOnce())
    const payload = (save.mock.calls[0] as unknown as [{data:Uint8Array}])[0]
    expect(JSON.parse(new TextDecoder().decode(payload.data))).toMatchObject({
      result:'437',verification:'verified',question:'19*23',run_id:'run'
    })
  })
  it('keeps the editor usable and cloud disabled for a private batch', async () => {
    render(<MemoryRouter><SimorghWorkspace profile="default" /></MemoryRouter>)
    const input = screen.getByRole('textbox')
    typeText(input,'sum of hours')
    fireEvent.change(screen.getByLabelText('Work files'), {target:{files:[
      new File(['hours\n2'],'a.csv'), new File(['hours\n3'],'b.tsv'), new File(['[]'],'c.json')
    ]}})
    await screen.findByRole('option',{name:'Local'})
    expect(screen.getByRole('textbox')).toBe(input)
    expect(input.textContent).toBe('sum of hours')
    expect(screen.getByRole('option',{name:'Local only'}).closest('select')?.disabled).toBe(true)
    expect(screen.getByText('c.json')).toBeTruthy()
    expect(work.mock.calls.map(([payload])=>payload.action)).toEqual(['open','readWorkspaces'])
  })

  it('starts a new Work session without reusing the result or invoking the agent', async () => {
    render(<MemoryRouter><SimorghWorkspace profile="default" /></MemoryRouter>)
    calculate()
    expect(await screen.findByText('437')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'New session' }))
    expect(screen.queryByText('437')).toBeNull()
    expect((screen.getByRole('textbox') as HTMLElement).textContent).toBe('')
    expect(work.mock.calls.map(([payload]) => payload.action)).toEqual(['open', 'calculate', 'close', 'open'])
  })

  it('submits the Work composer once on Enter and keeps the verified turn separate from the next draft', async () => {
    render(<MemoryRouter><SimorghWorkspace profile="default" /></MemoryRouter>)
    const input = screen.getByRole('textbox') as HTMLTextAreaElement
    typeText(input, '19 × 23')
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: true })
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true })
    expect(work.mock.calls.filter(([action]) => action.action === 'calculate')).toHaveLength(0)
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(await screen.findByText('437')).toBeTruthy()
    expect(input.textContent).toBe('')
    typeText(input, '55 × 7')
    expect(screen.getByText('19 × 23')).toBeTruthy()
    expect(work.mock.calls.filter(([action]) => action.action === 'calculate')).toHaveLength(1)
  })

  it('switches independently, calculates without an agent, and clears results on project changes', async () => {
    render(<MemoryRouter><SimorghWorkspace profile="default" /></MemoryRouter>)
    const toggle = screen.getByRole('switch')
    fireEvent.click(toggle)
    expect(screen.queryByRole('textbox')).toBeNull()
    fireEvent.click(toggle)
    calculate()
    expect(await screen.findByText('437')).toBeTruthy()
    expect(work).toHaveBeenCalledWith({ action: 'calculate', text: '19*23', profile: 'default', explanationEngine: undefined })
    expect(work.mock.calls.some(([payload]) => payload.action === 'models')).toBe(false)
    fireEvent.click(screen.getByRole('button', { name: 'Customer A' }))
    expect(screen.queryByText('437')).toBeNull()
    expect((screen.getByRole('textbox') as HTMLElement).textContent).toBe('')
  })

  it('defaults to local and uses the selected cloud engine only for explanation, preserving proof on poll failure', async () => {
    render(<MemoryRouter><SimorghWorkspace profile="default" /></MemoryRouter>)
    fireEvent.click(screen.getByRole('checkbox'))
    await screen.findByRole('option', { name: /openai.gpt_4o/ })
    const picker = screen.getByRole('combobox') as HTMLSelectElement
    expect(picker.value).toBe('local')
    fireEvent.change(picker, { target: { value: 'openai.gpt_4o' } })
    calculate()
    await waitFor(() => expect(work).toHaveBeenCalledWith({
      action: 'calculate', text: '19*23', profile: 'default', explanationEngine: 'openai.gpt_4o'
    }))
    expect(await screen.findByText(/service is unavailable/i, {}, { timeout: 3000 })).toBeTruthy()
    expect(screen.getByText('437')).toBeTruthy()
    expect(screen.getByText('Verified by Brain')).toBeTruthy()
  })
})


it('distinguishes user prohibitions from missing providers in Dutch and English', () => {
  expect(forecastIssue('work_clarify_negated', 'Voorspel de winst niet')).toContain('Op uw verzoek')
  expect(forecastIssue('work_clarify_negated', 'Do not forecast profit')).toContain('As requested')
  expect(forecastIssue('work_clarify_forecast_subject', 'Kun je dat voorspellen?')).toContain('welke periode')
})
