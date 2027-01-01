import { nativeWorkHashes } from './backend-env'
import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { parseEnv } from 'node:util'
import { hiddenWindowsChildOptions } from './windows-child-options'
import type { WorkAction, WorkReply, WorkResult } from '../src/store/work-surface'

type Row = [string,string,string,string]
type Local = { receipt: WorkResult; rows: Row[]; explain?:boolean } | { error:'invalid' } | { issue:string }
// Standalone Work shares the admitted interpreter with the Agent. Development
// builds can still exercise the packaged Work layout without a signing key.
type Settings = { guardHash?:string; interpreter?:string; home:string; online:boolean; allowed:(url:string)=>boolean; log?:(message:string)=>void; network?:Record<string,string> }
const symbols: Record<string,string> = {'+':'+','-':'−','*':'×','/':'÷','**':'^'}
const words: Record<string,string> = {'+':'plus','-':'minus','*':'times','/':'divided by','**':'to the power of'}
const fa: Record<string,string> = {'+':'به‌علاوهٔ','-':'منهای','*':'ضربدر','/':'تقسیم بر','**':'به توان'}

export function formatPlan(plan: unknown, rows: Row[], persian:boolean) {
  if (plan !== 'words' && plan !== 'symbols') throw new Error('Rejected presentation')
  const labels = plan === 'symbols' ? symbols : persian ? fa : words
  return rows.map(([op,a,b,c]) => {
    if (!Object.hasOwn(labels,op)) throw new Error('Unknown operation')
    const equation = a+' '+labels[op]+' '+b
    return plan === 'symbols' ? equation+' = '+c : persian ? equation+' برابر '+c+' است.' : equation+' equals '+c+'.'
  }).join('\n')
}

function providers(settings:Settings) {
  const file = path.join(settings.home,'.env')
  const config = fs.existsSync(file) ? parseEnv(fs.readFileSync(file,'utf8')) : {}
  const local = new URL(config.OLLAMA_HOST || process.env.OLLAMA_HOST || 'http://127.0.0.1:11434')
  if (!['http:','https:'].includes(local.protocol) || local.username || local.password ||
      !/^(localhost|127\.0\.0\.1|\[::1\]|100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+)$/.test(local.hostname)) {
    throw new Error('Invalid local endpoint')
  }
  return {local: local.origin}
}

function runtimeLayout(settings:Settings, request:{id?:string; multi?:boolean; question?:string; warm?:boolean}, signal?:AbortSignal):Promise<string[]> {
  const dir=path.join(process.resourcesPath,'work-brain')
  const exe=settings.interpreter ?? path.join(process.resourcesPath,'runtime','python',process.platform==='darwin'?'bin/python3.11':'python.exe')
  return new Promise((resolve,reject)=>{
    const child=execFile(exe,settings.interpreter ? ['--work-provider'] : ['-I','-B',path.join(dir,'work_provider.py')],
      hiddenWindowsChildOptions({cwd:dir,timeout:request.question||request.warm?125000:request.id?55000:18000,signal,maxBuffer:1024*1024,
        env:{SystemRoot:process.env.SystemRoot,TEMP:process.env.TEMP,TMP:process.env.TMP,
          USERPROFILE:process.env.USERPROFILE,YOUTAB_AGENT_HOME:settings.home,...settings.network}}),
      (error,stdout)=>{
        if(!error) try {
          const result=JSON.parse(String(stdout))
          if(Array.isArray(result) && result.every(x=>typeof x==='string')) return resolve(result)
        } catch { /* Never forward provider errors or credentials. */ }
        reject(new Error('Work provider unavailable'))
      })
    child.stdin?.on('error',reject)
    child.stdin?.end(JSON.stringify(request))
  })
}

// Only prepare an already installed local default. Discovery stays nonblocking.
let nextWarm = 0
function prepareLocalTranslation(settings:Settings) {
  if (settings.network && settings.allowed('http://127.0.0.1:11434') && Date.now()>nextWarm) {
    nextWarm=Date.now()+10*60_000
    const started=Date.now()
    void runtimeLayout(settings,{warm:true}).then(()=>settings.log?.('[work] prepare_ms='+ (Date.now()-started)))
      .catch(()=>settings.log?.('[work] prepare unavailable'))
  }
}

export async function personalModels(settings:Settings) {
  const extra=settings.network ? runtimeLayout(settings,{}).catch(()=>[]) : []
  const {local} = providers(settings)
  const models = new Set<string>()
  if (settings.allowed(local)) {
    try {
      const res = await fetch(local+'/api/tags',{redirect:'error',signal:AbortSignal.timeout(3500)})
      if (res.ok) for (const {name} of (await res.json() as any).models) {
        if (typeof name === 'string' && /^[\w./:-]{1,140}$/.test(name) && !/cloud|embed/i.test(name))
          models.add('ollama/'+name)
      }
    } catch { /* An absent local model must not disable personal API providers. */ }
  }
  if (models.has("ollama/qwen3.5:9b")) prepareLocalTranslation(settings)
  for(const id of await extra) models.add(id)
  return [...models]
}

export const personalWorkspace = 'local-attachments'

export async function desktopFile(home:string, job:Extract<WorkAction,{action:'xlsx'}>, settings?:Settings):Promise<WorkReply> {
  if (job.workspace !== personalWorkspace || job.peer || job.sheet || job.column ||
      Object.keys(job).some(k=>!['action','profile','workspace','bytes','extension','question','related','translate'].includes(k)))
    return {issue:'work_personal_scope_denied'}
  if (!(job.bytes instanceof Uint8Array) || !job.bytes.length || job.bytes.length > 32*1024*1024 ||
      typeof job.question !== 'string' || !job.question.trim() || job.question.length > 500 ||
      !['xlsx','csv','tsv','json'].includes(job.extension)) return {issue:'work_personal_format_unsupported'}
  if (job.related!==undefined && (!Array.isArray(job.related) ||
    !(job.related.length===1 && /^reconcile\s+invoice\s+totals\s+with\s+payments\s+by\s+invoice[.?]?$/i.test(job.question.trim()) && ['xlsx','csv','tsv','json'].includes(job.extension ?? '') ||
      job.related.length===2 && job.extension==='xlsx') ||
    Array.from(job.related).some(b=>!(b instanceof Uint8Array) || !b.length || b.length>32*1024*1024)))
    return {issue:'work_personal_scope_denied'}
  const files = [job.bytes,...(job.related??[])]
  // A failed signed helper must never downgrade to the development path.
  let hashes: string[], sha256: string
  if (settings?.interpreter) {
    if (!settings.guardHash) return {issue:'work_readback_unverified'}
    try {
      const result = await nativeWorkHashes(process.resourcesPath, settings.guardHash, files)
      hashes = result.hashes
      sha256 = result.sha256
    } catch { return {issue:'work_readback_unverified'} }
  } else {
    hashes = files.map(b=>createHash('sha256').update(b).digest('hex'))
    sha256 = hashes.length===1 ? hashes[0] : createHash('sha256').update(hashes.join('')).digest('hex')
  }
  const question=job.question.trim()
  let translation
  if (job.translate && !question.startsWith("/analysis ")) {
    try {
      if (!settings?.network) throw Error()
      const [encoded,timing]=await runtimeLayout(settings,{question})
      if (timing && /^\[\d{1,7}, \d{1,7}, \d{1,7}\]$/.test(timing))
        settings.log?.('[work] load_prompt_decode_ms='+timing)
      translation=JSON.parse(encoded)
      if (!translation?.dsl) throw Error()
    } catch { return {issue:'work_local_translation_unavailable'} }
  }
  const line = JSON.stringify({question,extension:job.extension,hashes,sizes:files.map(b=>b.length),translation})+'\n'
  try {
    const reply = await localRequest<WorkReply>(home,line,files,settings?.interpreter)
    if (reply.issue) return {issue:reply.issue}
    const data = reply.excel
    if (data && data.version === sha256 && /^[a-f0-9]{64}$/.test(data.receipt) &&
        /^[a-f0-9-]{36}$/.test(data.run) && data.value && Number.isSafeInteger(data.rows)) return {excel:data}
    return {issue:'work_readback_unverified'}
  } catch {
    return {issue:'work_personal_reader_unavailable'}
  }
}

export function desktopCalculation(home:string,text:string,interpreter?:string): Promise<Local> {
  return localRequest<Local>(home,JSON.stringify(text.trim()),undefined,interpreter)
}

function localRequest<T>(home:string,line:string,bytes?:Uint8Array[],interpreter?:string): Promise<T> {
  const dir = path.join(process.resourcesPath,'work-brain')
  const exe = interpreter ?? path.join(process.resourcesPath,'runtime','python',process.platform==='darwin'?'bin/python3.11':'python.exe')
  return new Promise((resolve,reject)=>{
    const child = execFile(exe,interpreter ? ['--work-calculation'] : ['-I','-B',path.join(dir,'work_calculation.py'),home],
      hiddenWindowsChildOptions({cwd:dir,timeout:bytes?60000:30000,maxBuffer:128*1024,
        env:{SystemRoot:process.env.SystemRoot,TEMP:process.env.TEMP,TMP:process.env.TMP,YOUTAB_AGENT_HOME:home}}),
      (error,stdout)=>{
        if(error) return reject(new Error('Local calculation failed'))
        try {resolve(JSON.parse(String(stdout)))} catch {reject(new Error('Invalid proof'))}
      })
    child.stdin?.on('error',reject)
    child.stdin?.write(line)
    for (const part of bytes??[]) child.stdin?.write(part)
    child.stdin?.end()
  })
}

// Ollama can emit unrelated math even with thinking off. Accept one layout enum only.
export function readLayout(raw: unknown) {
  if (typeof raw !== 'string' || raw.length > 128 ||
      !/^\s*\{\s*"layout"\s*:\s*"(words|symbols)"\s*\}\s*$/.test(raw))
    throw new Error('Rejected presentation')
  return JSON.parse(raw).layout as 'words'|'symbols'
}

export async function personalExplanation(settings:Settings,id:string,rows:Row[],persian:boolean, signal:AbortSignal) {
  if(settings.network && rows.length && !id.startsWith('ollama/')) {
    const [choice]=await runtimeLayout(settings,{id,multi:rows.length>1},signal)
    return formatPlan(choice,rows,persian)
  }
  const {local}=providers(settings)
  const model=id.slice(id.indexOf('/')+1)
  if (!id.startsWith('ollama/') || /cloud|embed/i.test(model)) throw new Error('Unavailable model')
  const url=local+'/api/chat'
  if (!settings.allowed(url) || !rows.length) throw new Error('No approved explanation')
  const style=rows.length===1?'words':'symbols'
  const messages=[{role:'user',content:'Select the layout in JSON. Prefer '+style+'.'}]
  const format={type:'object',properties:{layout:{type:'string',enum:['words','symbols']}},
    required:['layout'],additionalProperties:false}
  const res=await fetch(url,{method:'POST',redirect:'error',signal,headers:{'Content-Type':'application/json'},
    body:JSON.stringify({model,messages,format,stream:false,think:false,options:{temperature:0,num_predict:64}})})
  if (!res.ok) throw new Error('Provider unavailable')
  const result:any=await res.json()
  if (result.model !== model || result.done !== true || result.done_reason!=='stop' || result.remote_host || result.message?.tool_calls?.length) throw new Error('Incomplete response')
  return formatPlan(readLayout(result.message?.content),rows,persian)
}
