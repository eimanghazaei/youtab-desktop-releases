import { useStore } from '@nanostores/react'
import { useI18n } from '@/i18n'
import { Button } from '@/components/ui/button'
import { $activeProjectId, $projects } from '@/store/projects'
const labels = {
  en: [
    'Project file backups',
    'Project',
    'Load verified backups',
    'Choose a backup',
    'No verified backups yet.',
    'Load files',
    'More files',
    'Preview selected files',
    'Confirm file restore',
    'Chats are preserved. Only selected files are replaced. New files are not deleted. A verified pre-restore backup is saved.',
    'Files restored.',
    'Recovery incomplete. Pre-restore backup:',
    'No project folder selected.',
    'Select files to preview their current and backup hashes.'
  ],
  fa: [
    'پشتیبان فایل‌های پروژه',
    'پروژه',
    'دریافت پشتیبان‌های تأییدشده',
    'انتخاب پشتیبان',
    'هنوز پشتیبان تأییدشده‌ای وجود ندارد.',
    'دریافت فایل‌ها',
    'فایل‌های بیشتر',
    'پیش‌نمایش فایل‌های انتخابی',
    'تأیید بازیابی فایل‌ها',
    'چت‌ها حفظ می‌شوند. فقط فایل‌های انتخابی جایگزین می‌شوند؛ فایل جدید حذف نمی‌شود. پیش از بازیابی پشتیبان تأییدشده ذخیره می‌شود.',
    'فایل‌ها بازیابی شدند.',
    'بازیابی کامل نشد. پشتیبان پیش از بازیابی:',
    'پوشهٔ پروژه انتخاب نشده است.',
    'فایل‌ها را برای بررسی هش فعلی و پشتیبان انتخاب کنید.'
  ],
  nl: [
    'Projectbestandsback-ups',
    'Project',
    'Geverifieerde back-ups laden',
    'Kies back-up',
    'Nog geen geverifieerde back-ups.',
    'Bestanden laden',
    'Meer bestanden',
    'Geselecteerde bestanden bekijken',
    'Bestandsherstel bevestigen',
    'Chats blijven behouden. Alleen geselecteerde bestanden worden vervangen. Nieuwe bestanden blijven staan. Eerst wordt een geverifieerde herstelback-up opgeslagen.',
    'Bestanden hersteld.',
    'Herstel onvolledig. Back-up vooraf:',
    'Geen projectmap geselecteerd.',
    'Selecteer bestanden om de huidige en back-uphashes te bekijken.'
  ],
  zh: [
    '项目文件备份',
    '项目',
    '加载已验证备份',
    '选择备份',
    '尚无已验证备份。',
    '加载文件',
    '更多文件',
    '预览所选文件',
    '确认恢复文件',
    '聊天记录保留。仅替换所选文件，不删除新文件。恢复前会保存已验证备份。',
    '文件已恢复。',
    '恢复未完成。恢复前备份：',
    '尚未选择项目文件夹。',
    '选择文件以查看当前与备份哈希。'
  ],
  'zh-hant': [
    '專案檔案備份',
    '專案',
    '載入已驗證備份',
    '選擇備份',
    '尚無已驗證備份。',
    '載入檔案',
    '更多檔案',
    '預覽所選檔案',
    '確認還原檔案',
    '聊天記錄保留。僅替換所選檔案，不刪除新檔案。還原前會儲存已驗證備份。',
    '檔案已還原。',
    '還原未完成。還原前備份：',
    '尚未選擇專案資料夾。',
    '選擇檔案以檢視目前與備份雜湊。'
  ],
  ja: [
    'プロジェクトのファイルバックアップ',
    'プロジェクト',
    '検証済みバックアップを読み込む',
    'バックアップを選択',
    '検証済みバックアップはまだありません。',
    'ファイルを読み込む',
    'さらに表示',
    '選択したファイルを確認',
    'ファイル復元を確認',
    'チャットは保持されます。選択ファイルだけを置換し、新規ファイルは削除しません。復元前に検証済みバックアップを保存します。',
    'ファイルを復元しました。',
    '復元が未完了です。復元前バックアップ：',
    'プロジェクトフォルダーが未選択です。',
    '現在とバックアップのハッシュを確認するファイルを選択してください。'
  ],
  ar: [
    'نسخ ملفات المشروع الاحتياطية',
    'المشروع',
    'تحميل النسخ المتحققة',
    'اختر نسخة',
    'لا توجد نسخ متحققة بعد.',
    'تحميل الملفات',
    'ملفات إضافية',
    'معاينة الملفات المحددة',
    'تأكيد استعادة الملفات',
    'تُحفظ المحادثات. تُستبدل الملفات المحددة فقط ولا تُحذف الملفات الجديدة. تُحفظ نسخة متحققة قبل الاستعادة.',
    'تمت استعادة الملفات.',
    'الاستعادة غير مكتملة. النسخة السابقة:',
    'لم يُحدد مجلد المشروع.',
    'حدد الملفات لمراجعة بصماتها الحالية والاحتياطية.'
  ]
} as const

/** This Runtime has no verified projects.backups RPC. Never call restore against an unverified endpoint. */
export function ProjectBackupsPanel() {
  const { locale } = useI18n()
  const c = labels[locale] ?? labels.en
  const projects = useStore($projects)
  const active = useStore($activeProjectId)

  return (
    <section className="grid gap-3 border-t border-border/50 pt-4">
      <h3 className="font-medium">{c[0]}</h3>
      <label className="grid gap-1 text-sm">{c[1]}
        <select className="rounded-lg border border-border bg-background p-2" value={active ?? ''} disabled>
          <option value="">{c[12]}</option>
          {projects.filter(p => p.primary_path).map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
      </label>
      <Button disabled size="sm" variant="secondary">{c[2]}</Button>
      <p role="status" className="text-xs text-muted-foreground">{locale === 'fa' ? 'بازیابی فایل پروژه در این نسخهٔ Runtime در دسترس نیست.' : locale === 'nl' ? 'Bestandsherstel is niet beschikbaar in deze runtime.' : 'Project file recovery is unavailable in this Runtime.'}</p>
    </section>
  )
}
