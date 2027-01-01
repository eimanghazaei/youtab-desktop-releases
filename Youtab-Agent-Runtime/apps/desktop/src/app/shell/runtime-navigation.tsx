import { useI18n } from '@/i18n'
import { useStore } from '@nanostores/react'
import { useLocation, useNavigate } from 'react-router-dom'

import { appViewForPath, NEW_CHAT_ROUTE, sessionRoute } from '@/app/routes'
import { Button } from '@/components/ui/button'
import { $selectedStoredSessionId } from '@/store/session'
import { $simorghWorkOpen } from '@/store/work-surface'

export function RuntimeNavigation() {
  const { t } = useI18n()
  const location = useLocation()
  const navigate = useNavigate()
  const workOpen = useStore($simorghWorkOpen)

  function show(work: boolean) {
    $simorghWorkOpen.set(work)

    if (appViewForPath(location.pathname) !== 'chat') {
      const storedId = $selectedStoredSessionId.get()
      navigate(storedId ? sessionRoute(storedId) : NEW_CHAT_ROUTE)
    }
  }

  return (
    <>
      <span className="runtime-wordmark" dir="ltr">
        {t.visual.runtimeTitle}
      </span>
      <nav aria-label={t.visual.applications} className="runtime-navigation">
        <Button
          aria-pressed={!workOpen}
          onClick={() => show(false)}
          size="xs"
          variant="ghost"
        >
          {t.visual.runtimeTab}
        </Button>
        <Button
          aria-pressed={workOpen}
          onClick={() => show(true)}
          size="xs"
          variant="ghost"
        >
          {t.visual.workTab}
        </Button>
      </nav>
    </>
  )
}
