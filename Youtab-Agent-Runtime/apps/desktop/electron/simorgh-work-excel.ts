import { createHash } from 'node:crypto'
import type { WorkAction, WorkReply } from '../src/store/work-surface'

export async function readWorkExcel(job: Extract<WorkAction, {action:'xlsx'}>, portal: string,
  session: () => string | null | undefined): Promise<WorkReply> {
  const { bytes, workspace, sheet, column, extension, question } = job
  const token = session()
  if (!token || new URL(portal).hostname !== '127.0.0.1' || !(bytes instanceof Uint8Array)
      || bytes.length > 32*1024*1024 || !/^[A-Za-z0-9_-]{1,128}$/.test(workspace)
      || !/^(?:xlsx?|csv|tsv|json|pdf|docx|sqlite|db|sql|txt|png|jpe?g|webp)$/.test(extension)
      || typeof question !== 'string' || !question.trim() || question.length > 500) return { error: 'invalid' }
  const send = async (path: string, body: object, method = 'POST') => {
    if (session() !== token) throw new Error('account')
    const form = body instanceof FormData
    const res = await fetch(portal + '/v1/' + path, { method, redirect: 'error',
      headers: { Authorization: 'Bearer ' + token, ...(form ? {} : { 'Content-Type': 'application/json' }) },
      body: form ? body : JSON.stringify(body), signal: AbortSignal.timeout(60000) })
    if (!res.ok) {
      const detail = (await res.json().catch(() => ({})))?.detail
      throw new Error(typeof detail === 'string' && /^[a-z0-9_]{1,100}$/.test(detail) ? detail : 'HTTP ' + res.status)
    }
    return res
  }
  try {
    async function upload(bytes: Uint8Array) {
    const form = new FormData()
    form.append('workspace_mode','work_local')
    form.append('uploaded_file', new Blob([Uint8Array.from(bytes)]), 'work.' + extension)
    const { file_id: id } = await (await send('files/upload', form)).json()
    if (!/^[a-f0-9-]{36}$/.test(id)) throw new Error('invalid')
    const sha256 = createHash('sha256').update(bytes).digest('hex')
    return {id, sha256}
    }
    let comparison
    if (job.peer) {
      const {bytes, key, peer_key, peer_sheet, peer_column} = job.peer
      if (!(bytes instanceof Uint8Array) || bytes.length > 32*1024*1024 || extension !== 'xlsx') return {error:'invalid'}
      const peer = await upload(bytes)
      await send('files/' + peer.id + '/analysis-workspace', {workspace_id:workspace,sha256:peer.sha256,query:null},'PUT')
      comparison = {peer_file_id:peer.id,peer_sha256:peer.sha256,key,peer_key,peer_sheet,peer_column}
    }
    const {id, sha256} = await upload(bytes)
    const binding = await (await send('files/' + id + '/analysis-workspace', {
      workspace_id: workspace, sha256, register_work_read: true,
      ...(comparison ? {query:{operation:'dataset.scalar', data_format:'xlsx', sheet, column,
        aggregate:'sum',comparison,value_type:'number'}} : {work_question:question})
    }, 'PUT')).json()
    const {operation,aggregate} = binding
    const { analysis_version: version, tool_name: tool } = binding
    if (binding.sha256 !== sha256 || binding.file_id !== id || binding.workspace_id !== workspace ||
        !/^[a-f0-9]{64}$/.test(version) || !tool) return { error:'denied' }
    const { thread_id: thread } = await (await send('youtab_chat/threads', {title:'Excel'})).json()
    if (!/^[a-zA-Z0-9_-]{1,64}$/.test(thread)) return { error:'invalid' }
    const source = 'upload-' + id
    const res = await send('youtab_chat/threads/' + thread + '/messages', {
      content: 'Read ' + operation + ' for ' + id + ' from ' + source + '@' + version + ' in workspace ' + workspace + ' using ' + tool + '.',
      web_search:false, code_first_only:true, business_read:{workspace_id:workspace, tool_name:tool,
        source_id:source, source_version:version, operation_id:operation, entity_id:id, language:'en'}
    })
    const frames = (await res.text()).split(/\r?\n/).filter(l => l.startsWith('data: ')).map(l => JSON.parse(l.slice(6)))
    const report = frames.find(f => f.event_type === 'result_report')
    const proof = frames.find(f => f.event_type === 'tool_observation')
    if (session() !== token || !report?.run_id || report.verification !== 'verified' || frames.at(-1)?.done !== true
        || proof?.run_id !== report.run_id || proof.status !== 'verified' || proof.tool_name !== tool
        || proof.source_version !== version || proof.source_id !== source || proof.operation_id !== operation
        || !/^[0-9a-f]{64}$/.test(proof.source_receipt_sha256) || proof.readback_matches_observation !== true)
      return { issue:'Brain verification unavailable' }
    const observation = JSON.parse(frames.map(f => f.delta || '').join(''))
    const row = observation.rows?.[0]
    if (operation === 'dataset.top-groups' && observation.rows?.length)
      return {excel:{value:JSON.stringify(observation.rows),groups:observation.rows,rows:observation.rows.length,run:report.run_id,receipt:proof.source_receipt_sha256,version}}
    if (observation.rows?.length !== 1 || row.operation !== operation || row.aggregate !== (aggregate ?? 'row_count') ||
        (row.column ?? null) !== binding.column || row.value == null) return { error:'invalid' }
    if (comparison && row.difference == null) return {error:'invalid'}
    const summary = comparison ? ' · comparison ' + row.peer_total + ' · difference ' + row.difference +
      ' · matched keys ' + row.matched_keys + ' · unmatched ' + row.left_only + '/' + row.right_only +
      ' · unequal ' + row.unequal_keys + ' · maximum absolute difference ' + (row.max_abs_delta ?? 'N/A') : ''
    const display = String(row.value)
    const [n,d] = display.split('/').map(Number)
    const approx = d && Number.isFinite(n/d) ? '≈ ' + (n/d).toLocaleString('en-US',{maximumFractionDigits:8}) + ' · exact ' : ''
    const label = [binding.sheet, binding.column, binding.matched_lines ? 'matching lines' : ''].filter(Boolean).join(' · ')
    return { excel:{value:(label ? label+' · ' : '') + approx + display + summary, rows:row.rows_scanned, run:report.run_id,
      heading: label, amount: approx ? approx.split(' · ')[0] : display, exact: approx ? display : undefined,
      metrics:comparison ? [['Comparison',String(row.peer_total)],['Difference',String(row.difference)],
        ['Matched',String(row.matched_keys)],['Only in first',String(row.left_only)],['Only in second',String(row.right_only)],
        ['Unequal',String(row.unequal_keys)],['Largest absolute difference',String(row.max_abs_delta ?? 'N/A')]] : undefined,
      receipt:proof.source_receipt_sha256, version} }
  } catch (e) {
    const detail = e instanceof Error ? e.message : ''
    return { issue:/^(?:[a-z0-9_]{1,100}|HTTP \d{3})$/.test(detail) ? detail : 'Local Excel read failed' }
  }
}
