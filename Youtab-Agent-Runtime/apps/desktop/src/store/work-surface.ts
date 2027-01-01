import { atom } from 'nanostores'

// Per window. Never persist a Work mode or an explanation choice in the agent profile.
export const $simorghWorkOpen = atom(false)
// The existing left-hand pane hosts the Work controls only while Work is frontmost.
export const $workRail: import('nanostores').WritableAtom<HTMLElement | null> = atom<HTMLElement | null>(null)

export type WorkAction =
  | { action: 'readWorkspaces' }
  | { action: 'xlsx'; bytes: Uint8Array; workspace: string; extension: string; question: string; sheet?: string; column?: string
      related?: Uint8Array[]; translate?: boolean
      peer?: { bytes: Uint8Array; key: string; peer_key: string; peer_sheet: string; peer_column: string } }
  | { action: 'open'; project?:string; session?:string }
  | { action: 'close' | 'models' }
  | { action: 'calculate'; text: string; explanationEngine?: string }
  | { action: 'poll' | 'cancel'; runId: string }

export interface WorkResult {
  runId: string
  result: string
  verification: 'verified'
  eventHash?: string
  verifier?: string
  providerModel?: string
  status?: 'queued' | 'pending' | 'unavailable' | 'completed' | 'capacity_exceeded' | 'cancelled'
  explanation?: string
  retryAfter?: number
}

export type WorkEntry = {question:string; receipt?:WorkResult; excel?:WorkReply['excel']; issue?:string}
export type WorkSession = {id:string; entries:WorkEntry[]}
export type WorkReply = {
  history?:WorkSession[]
  active?:string
  historyUnavailable?:boolean
  personal?: boolean
  workspaces?: { id: string; name: string }[]
  excel?: { value: string; rows: number; run: string; receipt: string; version: string
    heading?: string; amount?: string; exact?: string; metrics?: [string,string][]; groups?: Record<string,unknown>[] }
  issue?: string
  models?: string[]
  receipt?: WorkResult
  error?: 'account' | 'denied' | 'invalid' | 'unavailable'
}
