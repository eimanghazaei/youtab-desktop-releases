import { createPortal } from 'react-dom'
import { AssistantRuntimeProvider, type ThreadMessage } from '@assistant-ui/react'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'
import { useRuntimeMessageRepository } from '@/app/chat/runtime-repository'
import { $workRail } from '@/store/work-surface'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { Backdrop } from '@/components/Backdrop'
import { Intro } from '@/components/chat/intro'

export function forecastIssue(issue: string | undefined, question: string) {
  const fa = /[\u0600-\u06ff]/.test(question)
  const nl = /\b(voorspel|voorspellen|voorspelling|berekenen|hoeveel|uren|totaal|winst|kosten|omzet|graag|bestand|welke|bereken|gemiddeld|rijen)\b/i.test(question)
  const ask = (persian:string, dutch:string, english:string) => fa ? persian : nl ? dutch : english
  if (issue === 'work_clarify_negated') return ask(
    'طبق درخواست شما هیچ محاسبه‌ای انجام نشد.',
    'Op uw verzoek is er niets berekend.',
    'As requested, no calculation was performed.')
  if (issue === 'work_clarify_forecast_subject') return ask(
    'چه چیزی را برای کدام دوره پیش‌بینی کنم؟',
    'Wat wilt u voorspellen en voor welke periode?',
    'What should I forecast and for which period?')
  const requirements: Record<string,string> = {
    work_clarify_analysis_contract: 'Check the operation, source format, mappings and evidence required by this analysis.',
    work_clarify_history: 'Insufficient history for a monthly profit and loss forecast. Supply a complete monthly ledger with period, revenue, costs and currency.',
    work_clarify_sources: 'Attach invoices first and payments second, in the same format.',
    work_clarify_churn: 'Provide dated customer activity, observation cutoff and a churn definition.',
    work_clarify_purchase: 'Provide purchase histories, observed non-purchases and a prediction horizon.',
    work_clarify_demand: 'Provide dated product quantities, coverage and stock-outs.',
    work_clarify_delivery: 'Provide order and actual delivery dates for completed orders.',
    work_clarify_decisions: 'Provide candidate actions, impact estimates and confidence evidence.',
    work_clarify_columns: /shipment/i.test(question) ? 'Provide order IDs and shipment status. Invoice IDs cannot establish order identity.' : 'Check required column names and missing values.',
  }
  if (issue && Object.hasOwn(requirements,issue)) return requirements[issue]
  if (issue === 'work_clarify_reconciliation') return ask(
    'برای تطبیق ساعت‌ها، ریز ساعات، مشخصات و گزارش جمع هر سریال لازم است. کدام برگه‌ها را تطبیق بدهم؟',
    'Welke urenregels, kenmerken en totalen per serienummer moet ik vergelijken?',
    'Which detail hours, feature list and totals by serial number should I compare?')
  if (issue === 'work_clarify_intent_mismatch') return ask(
    'ترجمه با درخواست شما یکی نبود. هیچ محاسبه‌ای انجام نشد. چه معیاری و چه عملیاتی مدنظر است؟',
    'De vertaling kwam niet overeen. Welke maat en bewerking bedoelt u?',
    'The translation did not match. Nothing was calculated. Which measure and operation did you mean?')
  if (issue === 'work_conflicting_instructions') return ask(
    'دستور متناقض رد شد. فقط عبارت محاسبه را وارد کنید.', 'Tegenstrijdige instructies geweigerd. Geef alleen de berekening.', 'Conflicting instructions rejected. Enter only the calculation.')
  if (issue === 'work_local_only') return ask(
    'محاسبه محلی به مرورگر یا اینترنت دسترسی ندارد.', 'De lokale berekening heeft geen toegang tot de browser of internet.', 'Browser access is blocked in local calculations. No network request was made.')
  if (issue === 'work_database_required') return ask(
    'کدام منبع مجاز را می‌خواهید؟ فایل خروجی را پیوست کنید.', 'Welke toegestane database bedoelt u? Voeg een export toe.', 'Which authorized database do you mean? Attach an export for local analysis or select a connected workspace.')
  if (issue === 'work_history_required') return ask(
    'برای پیش‌بینی، فایل سوابق تاریخ‌دار را پیوست کنید.', 'Voeg historische gegevens met datums toe voor een prognose.', 'Cannot forecast without data. Attach dated historical records and specify the forecast period.')
  if (issue === 'work_invalid_expression') return ask(
    'عبارت محاسبه کامل یا معتبر نیست.', 'Onvolledige of ongeldige berekening.', 'Incomplete or invalid calculation. Check the expression or attach a data source.')
  if (issue === 'work_personal_format_unsupported') return ask(
    'برای تحلیل شخصی فایل XLSX، CSV، TSV یا JSON پیوست کنید.',
    'Voeg voor lokale analyse een XLSX-, CSV-, TSV- of JSON-bestand toe.',
    'Attach an XLSX, CSV, TSV or JSON file for personal analysis.')
  if (issue === 'work_personal_scope_denied') return ask(
    'در حالت شخصی هر فایل جداگانه بررسی می‌شود. برای تطبیق دو منبع به فضای کاری مجاز نیاز دارید.',
    'Vergelijken van twee bronnen vereist een bevoegde werkruimte.',
    'Cross-source comparison requires an authorized workspace.')
  if (issue === 'work_readback_unverified' || issue === 'work_personal_reader_unavailable') return ask(
    'خواندن یا تأیید محلی فایل انجام نشد. نتیجهٔ تأییدشده‌ای در دسترس نیست.',
    'Het lokale resultaat kon niet worden bevestigd.',
    'Local file verification did not complete. No verified result is available.')
  if (issue === 'work_local_translation_unavailable') return ask(
    'مترجم محلی در دسترس نیست. نام ستون و عملیات را مشخص می‌کنید؟',
    'De lokale vertaler is niet beschikbaar. Welke kolom en berekening bedoelt u?',
    'The local translator is unavailable. Which column and calculation do you want?')
  if (issue === 'work_clarify_currency') return ask(
    'ارز واحدی مشخص نیست. کدام ارز و کدام ستون مبلغ را در نظر بگیرم؟',
    'Welke valuta en welke bedragkolom moet ik gebruiken?',
    'Which currency and amount column should I use?')
  if (issue === 'work_clarify_one_monthly_ledger') return ask(
    'کدام برگه شامل دوره، درآمد، هزینه و ارز در کنار هم است؟',
    'Welk blad bevat periode, omzet, kosten en valuta samen?',
    'Which sheet has period, revenue, costs and currency together?')
  if (issue && ['work_select_one_sheet','work_clarify_sheet_and_column','work_duplicate_column',
    'work_select_sheet_and_unique_column','work_unknown_sheet'].includes(issue)) return ask(
    'کدام برگه و ستون را می‌خواهید؟ به انتهای پرسش «در برگه "نام برگه"» اضافه کنید.',
    'Welk blad en welke kolom bedoelt u? Voeg op blad "bladnaam" toe aan uw vraag.',
    'Which sheet and column do you mean? Add in sheet "sheet name" to your question.')
  if (issue?.startsWith('work_clarify_') || issue === 'work_question_or_format_unsupported') return ask(
    'برای این درخواست نتیجه‌ای محاسبه نکردم. کدام ستون، عملیات و محدوده را می‌خواهید؟',
    'Er is niets berekend. Welke kolom, bewerking en selectie bedoelt u?',
    'Nothing was calculated. Which column, operation and scope do you mean?')
  if (issue === 'work_forecast_requires_registered_monthly_ledger_and_horizon') {
    if (fa) return 'برای پیش‌بینی سود و زیان، دفتر مالی ماهانهٔ ثبت‌شده و تعداد ماه‌های آینده لازم است.'
    return nl ? 'Geef een geregistreerd maandoverzicht en het aantal maanden voor de prognose op.'
      : 'Provide a registered monthly ledger and the number of months to forecast.'
  }
  const missing = issue?.match(/^work_forecast_map_required_((?:period|revenue|costs|currency)(?:_(?:period|revenue|costs|currency))*)$/)
  if (!missing) return
  const labels: Record<string, string> = fa
    ? {period:'دوره', revenue:'درآمد', costs:'هزینه', currency:'ارز'}
    : {period:'periode', revenue:'omzet', costs:'kosten', currency:'valuta'}
  const fields = missing[1].split('_').map(key => fa || nl ? labels[key] : key).join(fa ? '، ' : ', ')
  if (fa) return `سود و زیان را پیش‌بینی نکردم چون ستون‌های «${fields}» را در این فایل تشخیص ندادم. کدام گزارش مالی ماهانه این اطلاعات را دارد؟`
  return nl ? `Geen prognose gemaakt. Welk maandoverzicht bevat de ontbrekende kolommen voor ${fields}?`
    : `No forecast made. Which monthly report contains the missing columns for ${fields}?`
}

export function workClock(text:string, now=new Date()) {
  const q=text.trim().toLowerCase().replace(/[?؟]$/, '').trim()
  if (/^(امروز چه تاریخی است|تاریخ امروز|what is today's date|today's date|welke datum is het vandaag)$/.test(q))
    return {intent:'date', value:now.toLocaleDateString('sv-SE')}
  if (/^(ساعت چند است|ساعت چنده|what time is it|hoe laat is het)$/.test(q))
    return {intent:'time', value:now.toTimeString()}
}
import { ChatBar } from '@/app/chat/composer'
import { ComposerScopeProvider, type ComposerScope } from '@/app/chat/composer/scope'
import { atom } from 'nanostores'
import { createComposerAttachmentScope } from '@/store/composer'
import { transcribeAudio } from '@/youtab'
import { blobToDataUrl } from '@/app/session/hooks/use-prompt-actions/utils'
import { SquarePen } from '@/lib/icons'
import { ASSISTANT_BODY_CLASS, USER_BUBBLE_BASE_CLASS } from '@/components/chat/message-surfaces'
import { Button } from '@/components/ui/button'
import { CopyButton } from '@/components/ui/copy-button'
import { TextDownload } from '@/components/chat/download-actions'
import { Switch } from '@/components/ui/switch'
import { Checkbox } from '@/components/ui/checkbox'
import { ModelPickerDialog } from '@/components/model-picker'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $projectTree, openProjectAddFolder, openProjectCreate } from '@/store/projects'
import type { WorkAction, WorkReply, WorkResult, WorkEntry, WorkSession } from '@/store/work-surface'

type Profile = string | null

function WorkActions({run, question, value, proof}: {
  run:string; question:string; value:string; proof?:Record<string,unknown>
}) {
  const content = JSON.stringify({question, result:value, verification:'verified', run_id:run, ...proof}, null, 2)
  return <div className="flex flex-wrap items-center gap-2 text-xs text-(--ui-text-secondary)">
    <CopyButton text={value} label="Copy result" showLabel buttonSize="xs" />
    <span>JSON</span>
    <TextDownload name={'simorgh-'+run+'.json'} content={content} mimeType="application/json" />
  </div>
}

function FileAnswer({data,label,question}:{data:NonNullable<WorkReply['excel']>;label:string;question:string}) {
  const copy = useI18n().t.workCalculation
  const columns = [...new Set(data.groups?.flatMap(row=>Object.keys(row)))]
  return <div className="min-w-0 select-text space-y-3">
    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
      <span className="font-medium text-emerald-500">{copy.verified}</span>
      <span className="text-(--ui-text-secondary)">{data.rows.toLocaleString()} {data.groups?'groups':'rows'}</span>
    </div>
    {data.heading && <p dir="auto" className="text-(--ui-text-secondary)">{data.heading}</p>}
    {data.groups ? <div className="max-h-80 overflow-auto"><table className="w-full text-start text-xs tabular-nums">
      <thead><tr>{columns.map(k=><th className="p-2 text-start" key={k}>{k}</th>)}</tr></thead>
      <tbody>{data.groups.map((row,i)=><tr key={i} className="border-t">{columns.map(k=>
        <td dir="auto" key={k} className="p-2">{typeof row[k]==='object'?JSON.stringify(row[k]):String(row[k]??'')}</td>)}</tr>)}</tbody>
    </table></div> : <output dir="ltr" className="block break-all text-2xl font-semibold tabular-nums">{data.amount??data.value}</output>}
    {data.exact && <div className="break-all font-mono text-xs text-(--ui-text-secondary)">Exact · {data.exact}</div>}
    {data.metrics && <dl className="divide-y text-sm">{data.metrics.map(([key,val])=>
      <div key={key} className="flex flex-wrap justify-between gap-2 py-2"><dt>{key}</dt>
        <dd dir="ltr" className="break-all font-mono tabular-nums">{val}</dd></div>)}</dl>}
    <details className="break-all text-xs text-(--ui-text-secondary)"><summary className="cursor-pointer">{copy.brain}</summary>
      <div className="space-y-1 py-2 font-mono"><p>{data.run}</p><p>Receipt · {data.receipt}</p><p>Version · {data.version}</p></div>
    </details>
    <WorkActions run={data.run} question={question} value={data.value}
      proof={{file:label, rows:data.rows, receipt:data.receipt, version:data.version, groups:data.groups, metrics:data.metrics}} />
  </div>
}

async function request(profile: Profile, action: WorkAction): Promise<WorkReply> {
  try {
    return await window.youtabDesktop.simorghWork({ ...action, profile })
  } catch {
    return { error: 'unavailable' }
  }
}

function SavedTurn({entry}:{entry:WorkEntry}) {
  const copy = useI18n().t.workCalculation
  return <section className="space-y-2 border-b pb-3" data-slot="work-history">
    <p dir="auto" className="whitespace-pre-wrap break-words">{entry.question}</p>
    {entry.excel && <FileAnswer data={entry.excel} label={entry.excel.heading??'Local'} question={entry.question}/>}
    {entry.receipt && <div>
      <span className="text-xs text-emerald-500">{copy.verified}</span>
      <output className="block text-xl">{entry.receipt.result}</output>
      {entry.receipt.explanation && <p dir="auto">{entry.receipt.explanation}</p>}
      <details className="break-all text-xs"><summary>{copy.brain}</summary>{entry.receipt.runId} · {entry.receipt.eventHash}</details>
      <WorkActions run={entry.receipt.runId} question={entry.question} value={entry.receipt.result}
        proof={{event_hash:entry.receipt.eventHash,verifier:entry.receipt.verifier}}/>
    </div>}
    {entry.issue && <p dir="auto">{forecastIssue(entry.issue,entry.question)??entry.issue}</p>}
  </section>
}

function Calculator({ profile,project,session,selectSession }: {
  profile:Profile;project:string;session:string;selectSession:(id:string)=>void
}) {
  const [emptyMessages] = useState<never[]>([])
  const messageRepository = useRuntimeMessageRepository(emptyMessages)
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository, isRunning:false, onNew:async () => {}
  })
  const copy = useI18n().t.workCalculation
  const [submitted, setSubmitted] = useState('')
  const [clockResult,setClockResult] = useState('')
  const [explain, setExplain] = useState(false)
  const [engine, setEngine] = useState('local')
  const [models, setModels] = useState<string[]>()
  const [discovering, setDiscovering] = useState(false)
  const [personal,setPersonal] = useState(false)
  const [translate,setTranslate]=useState(false)
  const [history,setHistory]=useState<WorkSession[]>([])
  const [active,setActive]=useState('')
  const [savedTurns,setSavedTurns]=useState<WorkEntry[]>([])
  const [historyError,setHistoryError]=useState(false)
  const historyArea=useRef<HTMLDivElement>(null)
  function remember(reply:WorkReply,opening=false) {
    if(reply.historyUnavailable) setHistoryError(true)
    if(!reply.history || !reply.active) return
    setActive(reply.active)
    setHistory(reply.history)
    if(opening) setSavedTurns(reply.history.find(h=>h.id===reply.active)?.entries??[])
  }
  const [pickerOpen,setPickerOpen] = useState(false)
  const [catalogFailed, setCatalogFailed] = useState(false)
  const [error, setError] = useState<WorkReply['error']>()
  const [busy, setBusy] = useState(false)
  const [receipt, setReceipt] = useState<WorkResult>()
  const pending = receipt?.status === 'queued' || receipt?.status === 'pending'
  const generation = useRef(0)

  useEffect(() => {
    const id = ++generation.current
    void request(profile, { action: 'open',project,session }).then(reply => {
      if (id === generation.current) {
        setPersonal(!!reply.personal)
        remember(reply,true)
        setError(reply.error)
      }
    })
    return () => {
      ++generation.current
      void request(profile, { action: 'close' })
    }
  }, [profile,project,session])

  useEffect(() => {
    // Give the local translator a head start on explicit opt-in.
    // No attachment or question passes through model discovery.
    if (!explain && !pickerOpen && !(personal && translate)) return
    let disposed = false
    // Ollama may start after the renderer. Retry empty personal catalogs only,
    // with one request at a time and no callbacks surviving a profile switch.
    let timer: ReturnType<typeof setTimeout> | undefined
    const refresh = async (attempt: number) => {
      const reply = await request(profile, { action: 'models' })
      if (disposed) return
      setCatalogFailed(!reply.models)
      setModels(reply.models ?? [])
      if (personal && reply.models?.length === 0 && attempt < 3) {
        timer = setTimeout(() => void refresh(attempt + 1), 1000 * (2 ** attempt))
        return
      }
      setDiscovering(false)
      if (personal && reply.models) {
        const available=reply.models
        setEngine(old=>available.includes(old)?old:
          available.find(m=>m.startsWith('work-') && /\/qwen/i.test(m)) ??
          available.find(m=>m==='ollama/qwen3.5:9b') ?? available.find(m=>m.startsWith('ollama/')) ?? '')
      }
    }
    setDiscovering(true)
    void refresh(0)
    return () => { disposed = true; clearTimeout(timer) }
  }, [explain, profile, personal, pickerOpen, project, session, translate])

  useEffect(() => {
    const runId = receipt?.runId
    if (!runId || !pending) return
    const id = generation.current
    let timer: ReturnType<typeof setTimeout>
    const poll = async () => {
      const reply = await request(profile, { action: 'poll', runId })
      if (generation.current !== id) return
      const next = reply.receipt
      if (next?.status === 'pending' || next?.status === 'queued') {
        timer = setTimeout(poll, 1000)
      }
      // Only presentation fields can change after the initial receipt.
      setReceipt(current => current?.runId === runId ? { ...current, status: next?.status ?? 'unavailable',
        explanation: next?.explanation, retryAfter: next?.retryAfter } : current)
    }
    timer = setTimeout(poll, 750)
    return () => clearTimeout(timer)
  }, [pending, receipt?.runId, profile])

  const [scope] = useState<ComposerScope>(() => ({
    target:'work', attachments:createComposerAttachmentScope(), $messages:atom([]), $awaitingInput:atom(false)
  }))
  const attachments = useStore(scope.attachments.$attachments)
  const files = useRef(new Map<string,File>())
  const picker = useRef<HTMLInputElement>(null)
  const folders = useRef<HTMLInputElement>(null)
  const images = useRef<HTMLInputElement>(null)
  const [workspace, selectWorkspace] = useState('')
  const [spaces, setSpaces] = useState<WorkReply['workspaces']>()
  const [notice, notify] = useState('')
  const [results, setResults] = useState<{label:string; reply:WorkReply}[]>([])
  useEffect(()=>{
    if(historyArea.current) historyArea.current.scrollTop=historyArea.current.scrollHeight
  },[savedTurns,submitted,results,receipt])
  const privateFiles = attachments.length > 0 || busy && files.current.size > 0
  async function drop(data: DataTransfer) {
    const fallback = Array.from(data.files)
    const entries = Array.from(data.items).filter(i=>i.kind==='file').map(i=>i.webkitGetAsEntry?.())
    if (!entries.some(e=>e?.isDirectory)) return add(fallback)
    const batch: File[] = []
    let remaining = 512
    async function read(entry: FileSystemEntry | null) {
      if (!entry || --remaining < 0 || batch.length >= 64) throw new Error()
      if (entry.isFile) {
        const file = await new Promise<File>((ok,fail)=>(entry as FileSystemFileEntry).file(ok, fail))
        Object.defineProperty(file,'webkitRelativePath',{value:entry.fullPath.replace(/^\//,'')})
        batch.push(file)
        return
      }
      const reader = (entry as FileSystemDirectoryEntry).createReader()
      while (true) {
        const children = await new Promise<FileSystemEntry[]>((ok,fail)=>reader.readEntries(ok,fail))
        if (!children.length) return
        for (const child of children) await read(child)
      }
    }
    try {
      for (const entry of entries) await read(entry)
      if (!batch.length) notify('No files found')
      return add(batch)
    } catch { notify('Cannot read this folder. Select up to 64 accessible files.');return false }
  }
  function add(incoming: File[]) {
    if (!incoming.length || busy || pending) return false
    const total = [...files.current.values(), ...incoming]
    if (total.length > 64 || total.some(f => f.size > 32*1024*1024) ||
        total.reduce((sum,f) => sum + f.size,0) > 128*1024*1024) {
      notify('Choose up to 64 files · 32 MiB each · 128 MiB total')
      return false
    }
    setExplain(false)
    setPickerOpen(false)
    setEngine('local')
    notify('')
    for (const f of incoming) {
      const id = crypto.randomUUID()
      files.current.set(id,f)
      scope.attachments.add({id,kind:f.type.startsWith('image/')?'image':'file',
        label:f.webkitRelativePath || f.name,detail:Math.ceil(f.size/1024)+' KB'})
    }
    return true
  }
  useEffect(() => {
    if (!privateFiles) return
    let live = true
    void request(profile, {action:'readWorkspaces'}).then(reply => {
      if (!live) return
      const options = reply.workspaces || []
      setSpaces(options)
      selectWorkspace(old => options.some(o=>o.id===old) ? old : options.length===1 ? options[0].id : '')
      if (!options.length) notify(reply.issue || 'No authorized local workspace. Check Gateway and sign-in.')
    })
    return () => { live = false }
  }, [privateFiles,profile])

  async function submit(text:string, ids:string[]) {
    if (busy || pending) return false
    if (!text.trim()) { notify('Type a question about your files.'); return false }
    if (ids.length && (!workspace || ids.some(id => !files.current.has(id)))) {
      notify('Select an authorized workspace and attach the original files.')
      return false
    }
    const id = ++generation.current
    if(personal) setSavedTurns(history.find(h=>h.id===active)?.entries??[])
    setBusy(true)
    setReceipt(undefined)
    setError(undefined)
    setResults([])
    notify('')
    setSubmitted(text.trim())
    setClockResult('')
    try {
      if (!ids.length) {
        const clock=workClock(text)
        if(clock) {
          setClockResult(clock.value+' · Device clock')
          return true
        }
        const selected=explain && (!personal || models?.includes(engine)) ? engine : undefined
        const reply = await request(profile, {action:'calculate',text,explanationEngine:selected})
        if (generation.current !== id) return false
        remember(reply)
        if (reply.issue) {setResults([{label:'Work',reply}]);return false}
        if (!reply.receipt) {setError(reply.error ?? 'unavailable');return false}
        setReceipt(reply.receipt)
        if (explain && !selected) notify('Calculation only. Choose an available model for explanations.')
        return true
      }
      const compare = /^(?:compare|vergelijk|تطبیق) "([^"]+)"\."([^"]+)" (?:by|per|با) "([^"]+)" (?:with|met|و) "([^"]+)"\."([^"]+)" (?:by|per|با) "([^"]+)"$/i.exec(text.trim())
      const items = ids.map(key=>files.current.get(key)!)
      // Bind both inputs before invoking Brain. Never run reconciliation once per file.
      const pair = personal && items.length===2 && !compare && /^reconcile\b/i.test(text.trim()) &&
        items.every(f=>f.name.split('.').pop()?.toLowerCase()===items[0].name.split('.').pop()?.toLowerCase())
      const linked=pair || personal && items.length===3 && !compare && items.every(f=>/\.xlsx$/i.test(f.name)) &&
        /ساعت|ساعات|کارکرد|تطبیق|مغایرت|مقایسه|سه فایل|زیان|\b(hours?|uren|uur|match|reconcile|compare|vergelijk|kloppen|loss|verlies|three|drie)\b/i.test(text)
      if (compare && (items.length!==2 || items.some(f=>!f.name.toLowerCase().endsWith('.xlsx')))) {
        notify('Compare requires two Excel workbooks in detail, summary order.')
        return false
      }
      let accepted = true
      for (const file of compare || linked ? items.slice(0,1) : items) {
        if (generation.current !== id) return false
        const extension = file.name.split('.').pop()?.toLowerCase() || ''
        const label = compare || linked ? items.map(f=>f.name).join(' ↔ ') : file.webkitRelativePath || file.name
        let reply:WorkReply
        if (!/^(?:xlsx?|csv|tsv|json|pdf|docx|sqlite|db|sql|txt|png|jpe?g|webp)$/.test(extension)) {
          reply = {issue:'Unsupported format · not sent'}
        } else {
          reply = await request(profile, {action:'xlsx', workspace, extension, question:text.trim(),
            bytes:new Uint8Array(await file.arrayBuffer()),
            ...(personal && translate ? {translate:true} : {}),
            ...(linked ? {related:await Promise.all(items.slice(1).map(async f=>new Uint8Array(await f.arrayBuffer())))} : {}),
            ...(compare ? {sheet:compare[1],column:compare[2],peer:{
              key:compare[3],peer_sheet:compare[4],peer_column:compare[5],peer_key:compare[6],
              bytes:new Uint8Array(await items[1].arrayBuffer())}} : {})})
        }
        if (generation.current !== id) return false
        if (!reply.excel) accepted=false
        remember(reply)
        setResults(prev=>[...prev,{label,reply}])
      }
      if (accepted) ids.forEach(key=>files.current.delete(key))
      return accepted
    } catch { notify('File unavailable'); return false }
    finally { if (id===generation.current) setBusy(false) }
  }

  async function cancel(current: WorkResult) {
    const id = ++generation.current
    const reply = await request(profile, { action: 'cancel', runId: current.runId })
    if (generation.current === id) {
      setReceipt({ ...current, status: reply.receipt?.status ?? 'unavailable', explanation: reply.receipt?.explanation })
    }
  }

  return (
    <div data-slot="composer-bounds" className="flex min-h-0 flex-1 flex-col gap-4"
      onDragOver={e=>{if(e.dataTransfer.types.includes('Files'))e.preventDefault()}}
      onDropCapture={e=>{if(e.dataTransfer.files.length){e.preventDefault();e.stopPropagation();void drop(e.dataTransfer)}}}>
      {personal && history.length>0 && <select aria-label="Work sessions" className="max-w-72 truncate rounded-md bg-background px-2 py-1 text-xs"
        disabled={busy || pending} value={active} onChange={event=>selectSession(event.target.value)}>
        {!history.some(h=>h.id===active) && <option value={active}>{copy.newSession}</option>}
        {history.map(h=><option key={h.id} value={h.id}>{h.entries[0].question.slice(0,58)} · {h.entries.length}</option>)}
      </select>}
      {historyError && <p role="alert">Work history could not be saved or restored.</p>}
      <div ref={historyArea} data-slot="aui_thread-viewport" className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        {!submitted && !savedTurns.length && (
          <div className="flex h-full flex-col items-center justify-center gap-3">
            <Intro subtitle="Ask a question, attach files or drop a folder. File analysis stays local." />
            {error && <p role="alert" className="text-sm text-muted-foreground">{copy[error]}</p>}
          </div>
        )}
        <div data-slot="aui_thread-content" className="space-y-4 py-2">
          {savedTurns.map((entry,i)=><SavedTurn key={i} entry={entry}/>)}
          {submitted && <div data-role="user" className={cn(USER_BUBBLE_BASE_CLASS, 'whitespace-pre-wrap break-words')}>
            <span dir="auto">{submitted}</span>
          </div>}
          {submitted && error && <p role="alert">{copy[error]}</p>}
          {submitted && clockResult && <p role="status">{clockResult}</p>}
          {results.map(({label,reply},i)=><section key={i} className="min-w-0 space-y-3 break-words border-b py-4">
            <h2 dir="auto" className="text-sm font-semibold">{label}</h2>
            {reply.excel ? <FileAnswer label={label} question={submitted} data={reply.excel}/> : <p role="alert">{reply.issue?.startsWith('xlsx_name_errors_') ? '#NAME? cells · '+reply.issue.split('_').at(-1) :
              forecastIssue(reply.issue, submitted) || reply.issue?.replaceAll('_',' ') || reply.error || 'Unavailable'}</p>}
          </section>)}
          {receipt && (
            <section aria-label={copy.verified} aria-live="polite" data-slot="aui_assistant-message-content"
              className={cn(ASSISTANT_BODY_CLASS, 'space-y-2')}>
              <div className="text-xs font-medium text-emerald-600">{copy.verified}</div>
              <output className="block break-words text-2xl font-semibold" dir="auto">{receipt.result}</output>
              {receipt.status && <p className="text-xs">{receipt.status === 'unavailable' ? copy.model + ' · ' : ''}{copy[receipt.status]}
                {receipt.retryAfter && ' · ' + copy.retry.replace('{s}', String(receipt.retryAfter))}</p>}
              {pending && <Button variant="outline" type="button" onClick={() => void cancel(receipt)}>{copy.cancel}</Button>}
              {receipt.explanation && <p dir="auto" className="whitespace-pre-wrap">{receipt.explanation}</p>}
              {receipt.providerModel && <p className="text-xs">{receipt.providerModel}</p>}
              <details className="break-all text-xs text-(--ui-text-secondary)"><summary>{copy.brain}</summary>{receipt.runId}
                {receipt.eventHash && <div>Local · {receipt.verifier} · {receipt.eventHash}</div>}</details>
              <WorkActions run={receipt.runId} question={submitted} value={receipt.result}
                proof={{explanation:receipt.explanation,event_hash:receipt.eventHash,verifier:receipt.verifier,evidence_refs:['brain:'+receipt.runId+':code_verified','brain:'+receipt.runId+':run_closed']}} />
            </section>
          )}
        </div>
      </div>
      <input ref={picker} hidden multiple type="file" aria-label="Work files" onChange={e=>{add(Array.from(e.target.files || []));e.target.value=''}} />
      <input ref={images} hidden multiple type="file" accept="image/*" aria-label="Work images" onChange={e=>{add(Array.from(e.target.files || []));e.target.value=''}} />
      <input ref={el=>{folders.current=el;el?.setAttribute('webkitdirectory','')}} hidden multiple type="file" aria-label="Work folder" onChange={e=>{add(Array.from(e.target.files || []));e.target.value=''}} />
      <div className="flex flex-wrap items-center gap-2 text-xs">
        {privateFiles ? <>
          <select aria-label="Workspace" value={workspace} disabled={busy} onChange={e=>selectWorkspace(e.target.value)}>
            <option value="">Workspace</option>{spaces?.map(w=><option key={w.id} value={w.id}>{w.name}</option>)}
          </select>
          <span>{personal ? 'Local Brain · XLSX, CSV, TSV, JSON' : 'Files stay local'}</span>
          {personal && <label className="flex items-center gap-1">
            <Checkbox disabled={busy} checked={translate} onCheckedChange={v=>setTranslate(v===true)}/>
            Qwen · Translate question only
          </label>}
        </> : <label className="flex items-center gap-2">
          <Checkbox checked={explain} disabled={busy || pending} onCheckedChange={v=>{setExplain(v===true);if (!personal) setEngine('local')}} />
          {copy.explain}
        </label>}
        {busy && <span role="status">{copy.busy}</span>}
        {notice && <span role="alert">{notice}</span>}
        {personal && !privateFiles && <span>Local Brain · {explain ? (models?.includes(engine) ? 'Only layout hints go to the model' : discovering ? copy.checking : catalogFailed ? copy.catalogFailed : models?.length ? 'Choose a model' : copy.none) : 'No model calls'}</span>}
        {!personal && explain && !privateFiles && <span>{!models ? copy.checking : catalogFailed ? copy.catalogFailed :
          !models.length ? copy.none : engine === 'local' ? copy.localHint : copy.cloudHint}</span>}
      </div>
      {personal && pickerOpen && !privateFiles && (!discovering || !!models?.length) && <ModelPickerDialog open onOpenChange={setPickerOpen}
        profile={profile ?? 'default'} currentModel={engine.split('/').slice(1).join('/')} currentProvider={engine.split('/')[0]}
        workProviders={Array.from(new Set((models??[]).map(id=>id.split('/')[0]))).map(slug=>({slug,name:slug==='ollama'?'Ollama':slug==='deepseek'?'DeepSeek':slug,
          models:(models??[]).filter(m=>m.startsWith(slug+'/')).map(m=>m.slice(slug.length+1))})).filter(p=>p.models.length)}
        onSelect={({provider,model})=>{setEngine(provider+'/'+model);setExplain(true)}} />}
      <AssistantRuntimeProvider runtime={runtime}><ComposerScopeProvider value={scope}>
        <ChatBar disabled={busy || pending} busy={false} focusKey="work" onCancel={()=>{}}
          state={{model:{model:engine,provider:'work',canSwitch:false},
            tools:{enabled:!busy && !pending,label:'Add files'}, voice:{enabled:true,active:false},
            placeholder:privateFiles ? 'Ask about files · sum of hours, count rows, find "invoice"…' : 'Ask Simorgh or type a calculation…',
            modelControl:personal && !privateFiles ? <Button type="button" variant="outline" size="sm"
              aria-label={copy.model} disabled={busy || pending} className="max-w-48 rounded-full"
              onClick={()=>setPickerOpen(v=>!v)}><span className="truncate">{discovering && pickerOpen && !models?.length ? copy.checking : explain && engine.includes('/') ? engine.slice(engine.indexOf('/')+1) : 'Choose model'} ▾</span></Button>
              : <select aria-label={copy.model} disabled={privateFiles || busy || pending}
              className="max-w-36 truncate rounded-full border bg-background px-2 py-1 text-xs"
              value={privateFiles ? 'files' : explain ? engine : 'off'}
              onPointerDown={()=>{if (!privateFiles && !models) void request(profile,{action:'models'}).then(r=>setModels(r.models || []))}}
              onChange={e=>{setExplain(e.target.value!=='off');setEngine(e.target.value==='off'?'local':e.target.value)}}>
              {privateFiles && <option value="files">Local only</option>}
              <option value="off">Model · Off</option>
              <option value="local">Qwen 3.5 9B · {copy.local}</option>
              {models?.map(m=><option key={m} value={m}>{m} · {copy.cloud}</option>)}
            </select>}}
          onPickFiles={()=>picker.current?.click()} onPickImages={()=>images.current?.click()} onPickFolders={()=>folders.current?.click()}
          onPasteClipboardImage={async () => {
            try {
              const items = await navigator.clipboard.read()
              for (const item of items) {
                const type = item.types.find(t=>t.startsWith('image/'))
                if (type) return add([new File([await item.getType(type)],'paste.'+type.split('/')[1],{type})])
              }
            } catch { notify('Clipboard image unavailable') }
            return false
          }}
          onAttachImageBlob={blob=>add([new File([blob],'paste.'+(blob.type.split('/')[1] || 'png'),{type:blob.type})])}
          onAttachDroppedItems={items=>add(items.flatMap(item=>item.file?[item.file]:[]))}
          onRemoveAttachment={id=>{files.current.delete(id);scope.attachments.remove(id);notify('')}}
          onTranscribeAudio={async audio=>(await transcribeAudio(await blobToDataUrl(audio),audio.type)).transcript}
          onSubmit={(value,options)=>submit(value,options?.attachments?.map(a=>a.id) ?? [])}/>
      </ComposerScopeProvider></AssistantRuntimeProvider>

    </div>
  )
}

export function SimorghWorkspace({ profile }: { profile: Profile }) {
  const copy = useI18n().t.workCalculation
  const projects = useStore($projectTree).filter(project => !project.isAuto && !project.isNoProject && !project.archived)
  const [projectId, setProjectId] = useState('')
  const selected = projects.find(project => project.id === projectId)
  const [enabled, setEnabled] = useState(true)
  const [revision, setRevision] = useState(0)
  const [session,setSession]=useState('')
  const chooseSession=(id:string)=>{setSession(id);setRevision(v=>v+1)}
  useEffect(()=>setSession(''),[profile,selected?.id,enabled])

  useEffect(() => window.youtabDesktop?.onPowerResume?.(event => {
    if (event?.authChanged || event?.nativeRecovery?.kind === 'auth') setRevision(value => value + 1)
  }), [])

  const rail = useStore($workRail)
  const controls = (
      <aside aria-label="Workspaces" className="flex h-full w-full min-w-0 flex-col gap-1 overflow-y-auto border-e border-(--sidebar-edge-border) bg-(--ui-sidebar-surface-background) px-2.5 pb-2 pt-[calc(var(--titlebar-height)+0.375rem)]">
        <Button size="sm" variant="ghost" className="h-8 justify-start gap-2 rounded-full text-[0.8125rem] font-medium" onClick={() => chooseSession('new')}>
          <SquarePen className="size-4" />{copy.newSession}
        </Button>
        <div className="runtime-section-heading">Work</div>
        <Button variant={selected ? 'ghost' : 'secondary'} size="sm" onClick={() => setProjectId('')}>{copy.private}</Button>
        {projects.map(project => (
          <Button key={project.id} size="sm" className="justify-start truncate" onClick={() => setProjectId(project.id)}
            variant={project.id === selected?.id ? 'secondary' : 'ghost'}>{project.label}</Button>
        ))}
        <Button onClick={openProjectCreate} size="sm" variant="outline">{copy.create}</Button>
      </aside>
  )
  return (
    <section aria-label="Simorgh Work" className="flex h-full min-h-0 w-full bg-(--ui-editor-surface-background)">
      {rail ? createPortal(controls, rail) : (
        <div className="w-52 max-w-[32%] shrink-0">{controls}</div>
      )}
      <div className="relative isolate min-w-0 flex-1 overflow-y-auto bg-(--ui-chat-surface-background)">
        <Backdrop />
        <div className="relative z-10 mx-auto flex h-full min-h-96 max-w-(--composer-width) flex-col gap-4 px-6 py-6 text-sm">
          <div className="flex items-center justify-between gap-4">
            <h1 className="min-w-0 truncate text-[0.8125rem] font-medium">{selected?.label ?? copy.private}</h1>
            <label className="flex items-center gap-2 font-medium">
              <Switch size="xs" checked={enabled} onCheckedChange={setEnabled} />
              Simorgh
            </label>
          </div>

          {selected && !selected.path
            ? <Button onClick={() => openProjectAddFolder({ id: selected.id, name: selected.label })}>{copy.attach}</Button>
            : enabled
              ? <Calculator key={JSON.stringify([profile, selected?.id, revision])} profile={profile}
                  project={selected?.id??''} session={session} selectSession={chooseSession} />
              : <p>{copy.off}</p>}
        </div>
      </div>
    </section>
  )
}
