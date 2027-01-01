import { useI18n } from '@/i18n'
import { FolderOpen } from '@/lib/icons'
import { Input } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import { openProjectCreate } from '@/store/projects'
import { SectionHeading } from './primitives'
import { workspaceProjectCopy } from './workspace-project-copy'

export function WorkspaceProjectSetting({ heading = true, onOpen }: { heading?: boolean; onOpen?: () => void }) {
  const { locale, t } = useI18n()
  const c = workspaceProjectCopy(locale)
  return (
    <div className="mb-6 grid gap-3">
      {heading && <SectionHeading icon={FolderOpen} title={c.title} />}
      <p className="text-sm text-(--ui-text-secondary)">{c.nativeRequired}</p>
      <label className="grid gap-2 text-sm">{c.name}<Input disabled /></label>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" disabled><FolderOpen />{c.choose}</Button>
        <Button size="sm" variant="outline" type="button" onClick={() => { onOpen?.(); openProjectCreate() }}>
          {t.workCalculation.create}
        </Button>
      </div>
    </div>
  )
}
