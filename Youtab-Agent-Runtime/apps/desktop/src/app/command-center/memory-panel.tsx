import { useCallback, useEffect, useMemo, useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { AlertCircle, Trash2 } from '@/lib/icons'
import { cn } from '@/lib/utils'

// The engine can be taught a word's meaning in a prompt ("cus is customer"). This
// panel is where an operator SEES that vocabulary and fixes it. Two rules shape it:
//
// 1. Reads and writes carry their scope explicitly. The facts are per tenant +
//    workspace; the scope comes from the deployment config when it is set, and an
//    unconfigured deployment shows "not configured" instead of inventing one.
// 2. Writing is a sentence, not a form. The engine validates the same grammar it
//    would see in a prompt, so the panel can never store a fact the prompt path
//    could not produce — and the gateway's rejection text is shown verbatim.

const SCOPE_KEY = 'youtab.semantic.scope'

interface VocabularyFact {
  phrase: string
  kind: string
  entity: string
  column?: string
  means?: string
}

interface BridgeReply {
  ok: boolean
  payload?: Record<string, unknown>
  code?: string
  detail?: string
}

interface Bridge {
  list?: (payload: { tenantId: string; workspaceId: string }) => Promise<BridgeReply>
  teach?: (payload: { sentence: string; tenantId: string; workspaceId: string }) => Promise<BridgeReply>
  forget?: (payload: { phrase: string; tenantId: string; workspaceId: string }) => Promise<BridgeReply>
  scope?: () => Promise<BridgeReply>
}

function bridge(): Bridge | null {
  const desktop = (window as unknown as { youtabDesktop?: { semanticVocabulary?: Bridge } }).youtabDesktop

  return desktop?.semanticVocabulary ?? null
}

function storedScope(): { tenantId: string; workspaceId: string } {
  try {
    const raw = window.localStorage.getItem(SCOPE_KEY)

    if (!raw) {
      return { tenantId: '', workspaceId: '' }
    }

    const parsed = JSON.parse(raw) as { tenantId?: unknown; workspaceId?: unknown }

    return {
      tenantId: typeof parsed.tenantId === 'string' ? parsed.tenantId : '',
      workspaceId: typeof parsed.workspaceId === 'string' ? parsed.workspaceId : ''
    }
  } catch {
    return { tenantId: '', workspaceId: '' }
  }
}

/** Rebuild the teaching sentence for a row, so "edit" goes through the same validated path. */
export function sentenceFor(fact: VocabularyFact): string {
  if (fact.kind === 'column_alias' && fact.column) {
    return `${fact.phrase} is ${fact.column} column of ${fact.entity}`
  }

  if (fact.kind === 'value' && fact.column) {
    // The stored meaning is an operator+literal ("contract_expired eq false"), which is
    // not the words the operator typed. Prefill up to `means` and let them restate it.
    return `${fact.phrase} in the ${fact.column} column of ${fact.entity} means `
  }

  return `${fact.phrase} is ${fact.entity}`
}

function factsOf(payload: Record<string, unknown> | undefined): VocabularyFact[] {
  const rows = payload?.facts

  if (!Array.isArray(rows)) {
    return []
  }

  return rows.flatMap(row => {
    if (typeof row !== 'object' || row === null) {
      return []
    }

    const fact = row as Record<string, unknown>

    return typeof fact.phrase === 'string' && typeof fact.entity === 'string'
      ? [{
          column: typeof fact.column === 'string' ? fact.column : undefined,
          entity: fact.entity,
          kind: typeof fact.kind === 'string' ? fact.kind : 'entity_alias',
          means: typeof fact.means === 'string' ? fact.means : undefined,
          phrase: fact.phrase
        }]
      : []
  })
}

/** Memory panel — the learned vocabulary the semantic engine interprets with. */
export function MemoryPanel() {
  const { t } = useI18n()
  const copy = t.commandCenter.vocabulary

  const [scope, setScope] = useState(storedScope)
  const [draftTenant, setDraftTenant] = useState(scope.tenantId)
  const [draftWorkspace, setDraftWorkspace] = useState(scope.workspaceId)
  const [facts, setFacts] = useState<VocabularyFact[]>([])
  const [sentence, setSentence] = useState('')
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const configured = useMemo(() => Boolean(scope.tenantId && scope.workspaceId), [scope])

  const load = useCallback(async (target: { tenantId: string; workspaceId: string }) => {
    if (!target.tenantId || !target.workspaceId) {
      setLoading(false)

      return
    }

    const api = bridge()

    if (!api?.list) {
      setLoading(false)
      setError(copy.unavailable)

      return
    }

    setLoading(true)
    const reply = await api.list(target)

    if (reply.ok) {
      setFacts(factsOf(reply.payload))
      setError('')
    } else {
      setError(reply.detail ?? copy.loadFailed)
    }

    setLoading(false)
  }, [copy.loadFailed, copy.unavailable])

  // Prefill the scope from the deployment config the first time, then respect what the
  // operator chose (a panel that re-defaults under them is a way to edit the wrong one).
  useEffect(() => {
    let cancelled = false

    if (configured) {
      void load(scope)

      return () => void (cancelled = true)
    }

    bridge()?.scope?.().then(reply => {
      if (cancelled || !reply.ok) {
        setLoading(false)

        return
      }

      const tenant = typeof reply.payload?.tenant_id === 'string' ? reply.payload.tenant_id : ''
      const workspace = typeof reply.payload?.workspace_id === 'string' ? reply.payload.workspace_id : ''

      if (tenant && workspace) {
        setScope({ tenantId: tenant, workspaceId: workspace })
        setDraftTenant(tenant)
        setDraftWorkspace(workspace)
        void load({ tenantId: tenant, workspaceId: workspace })
      } else {
        setLoading(false)
      }
    }).catch(() => setLoading(false))

    return () => void (cancelled = true)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const applyScope = async () => {
    const next = { tenantId: draftTenant.trim(), workspaceId: draftWorkspace.trim() }

    setScope(next)
    window.localStorage.setItem(SCOPE_KEY, JSON.stringify(next))
    setNotice('')
    await load(next)
  }

  const teach = async (text: string) => {
    const api = bridge()

    if (!api?.teach || !configured) {
      return
    }

    setBusy(true)
    const reply = await api.teach({ sentence: text.trim(), ...scope })

    if (reply.ok) {
      setFacts(factsOf(reply.payload))
      setSentence('')
      setError('')
      setNotice(copy.saved)
    } else {
      setNotice('')
      setError(reply.detail ?? copy.saveFailed)
    }

    setBusy(false)
  }

  const forget = async (phrase: string) => {
    const api = bridge()

    if (!api?.forget) {
      return
    }

    setBusy(true)
    const reply = await api.forget({ phrase, ...scope })

    if (reply.ok) {
      setFacts(factsOf(reply.payload))
      setError('')
      setNotice(copy.forgotten(phrase))
    } else {
      setError(reply.detail ?? copy.saveFailed)
    }

    setBusy(false)
  }

  return (
    <div className="flex h-full min-h-0 flex-col gap-4 overflow-y-auto p-4">
      <div className="flex flex-col gap-1">
        <h3 className="text-sm font-medium">{copy.title}</h3>
        <p className="text-xs text-muted-foreground">{copy.description}</p>
      </div>

      <div className="grid gap-2 sm:grid-cols-2">
        <label className="flex flex-col gap-1 text-xs">
          <span className="text-muted-foreground">{copy.tenant}</span>
          <input
            className="h-8 rounded-md border border-border bg-transparent px-2 text-xs outline-none focus:border-primary"
            onChange={event => setDraftTenant(event.target.value)}
            spellCheck={false}
            value={draftTenant}
          />
        </label>
        <label className="flex flex-col gap-1 text-xs">
          <span className="text-muted-foreground">{copy.workspace}</span>
          <input
            className="h-8 rounded-md border border-border bg-transparent px-2 text-xs outline-none focus:border-primary"
            onChange={event => setDraftWorkspace(event.target.value)}
            spellCheck={false}
            value={draftWorkspace}
          />
        </label>
      </div>

      <div className="flex items-center gap-2">
        <Button disabled={busy} onClick={() => void applyScope()} size="sm" variant="outline">
          {copy.applyScope}
        </Button>
        {!configured && <span className="text-xs text-muted-foreground">{copy.scopeRequired}</span>}
      </div>

      <form
        className="flex flex-col gap-2"
        onSubmit={event => {
          event.preventDefault()

          if (sentence.trim().length > 2) {
            void teach(sentence)
          }
        }}
      >
        <label className="flex flex-col gap-1 text-xs">
          <span className="text-muted-foreground">{copy.sentenceLabel}</span>
          <div className="flex gap-2">
            <input
              className="h-8 flex-1 rounded-md border border-border bg-transparent px-2 text-xs outline-none focus:border-primary"
              disabled={!configured || busy}
              onChange={event => setSentence(event.target.value)}
              placeholder={copy.sentencePlaceholder}
              spellCheck={false}
              value={sentence}
            />
            <Button disabled={!configured || busy || sentence.trim().length < 3} size="sm" type="submit">
              {copy.save}
            </Button>
          </div>
        </label>
        <p className="text-[11px] text-muted-foreground">{copy.sentenceHint}</p>
      </form>

      {error && (
        <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-2 text-xs text-destructive">
          <AlertCircle className="mt-0.5 size-3.5 shrink-0" />
          <span className="whitespace-pre-wrap">{error}</span>
        </div>
      )}
      {!error && notice && <p className="text-xs text-muted-foreground">{notice}</p>}

      <div className="flex min-h-0 flex-col">
        <div className="flex items-center justify-between pb-2 text-xs text-muted-foreground">
          <span>{copy.count(facts.length)}</span>
          <Button disabled={busy || !configured} onClick={() => void load(scope)} size="sm" variant="ghost">
            {copy.reload}
          </Button>
        </div>

        {loading ? (
          <p className="py-6 text-center text-xs text-muted-foreground">{copy.loading}</p>
        ) : facts.length === 0 ? (
          <p className="py-6 text-center text-xs text-muted-foreground">{copy.empty}</p>
        ) : (
          <table className="w-full text-left text-xs">
            <thead className="text-[11px] uppercase tracking-wide text-muted-foreground">
              <tr className="border-b border-border">
                <th className="py-1.5 pr-2 font-medium">{copy.columns.phrase}</th>
                <th className="py-1.5 pr-2 font-medium">{copy.columns.kind}</th>
                <th className="py-1.5 pr-2 font-medium">{copy.columns.target}</th>
                <th className="py-1.5 pr-2 font-medium">{copy.columns.means}</th>
                <th className="py-1.5 font-medium" />
              </tr>
            </thead>
            <tbody>
              {facts.map(fact => (
                <tr className="border-b border-border/60 align-top" key={`${fact.kind}:${fact.phrase}:${fact.entity}`}>
                  <td className="py-1.5 pr-2 font-mono">{fact.phrase}</td>
                  <td className="py-1.5 pr-2">
                    <Badge variant="muted">{copy.kinds[fact.kind] ?? fact.kind}</Badge>
                  </td>
                  <td className="py-1.5 pr-2 font-mono">
                    {fact.column ? `${fact.entity}.${fact.column}` : fact.entity}
                  </td>
                  <td className="py-1.5 pr-2 text-muted-foreground">{fact.means ?? '—'}</td>
                  <td className="py-1.5">
                    <div className="flex justify-end gap-1">
                      <Button
                        className={cn('h-6 px-2 text-[11px]')}
                        disabled={busy}
                        onClick={() => {
                          setSentence(sentenceFor(fact))
                          setNotice(copy.editHint)
                        }}
                        size="sm"
                        variant="ghost"
                      >
                        {copy.edit}
                      </Button>
                      <Button
                        aria-label={copy.forgetLabel(fact.phrase)}
                        className="h-6 px-1.5"
                        disabled={busy}
                        onClick={() => void forget(fact.phrase)}
                        size="sm"
                        variant="ghost"
                      >
                        <Trash2 className="size-3.5" />
                      </Button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}
