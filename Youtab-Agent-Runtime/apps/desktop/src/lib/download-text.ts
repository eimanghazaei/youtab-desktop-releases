/** Desktop returns a confirmed native destination. Browser fallback reports
 * only a requested download; it cannot claim where the browser saved it. */
export async function downloadBytes(
  name: string,
  bytes: Uint8Array,
  mimeType = 'application/octet-stream',
  mode: 'download' | 'save-as' = 'download'
) {
  if (window.youtabDesktop?.exportContent) {
    return window.youtabDesktop.exportContent({ name, data: bytes, mode })
  }

  if (mode === 'save-as') {
    throw new Error('Save as requires the current Youtab Desktop application.')
  }

  // Copy into a fresh ArrayBuffer-backed view: `Blob` rejects a view that may
  // be SharedArrayBuffer-backed, which is how `Uint8Array<ArrayBufferLike>` types.
  const blobUrl = URL.createObjectURL(new Blob([new Uint8Array(bytes)], { type: mimeType }))
  const link = document.createElement('a')

  link.href = blobUrl
  link.download = name
  link.rel = 'noopener noreferrer'
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(blobUrl), 30_000)

  return { status: 'started' as const }
}

export async function downloadTextFile(
  name: string,
  content: string,
  mimeType = 'text/plain',
  mode: 'download' | 'save-as' = 'download'
) {
  return downloadBytes(name, new TextEncoder().encode(content), `${mimeType};charset=utf-8`, mode)
}
