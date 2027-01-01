/**
 * after-pack.mjs — electron-builder afterPack hook.
 *
 * Stamps the Youtab icon + identity onto the packed Windows Youtab.exe via
 * rcedit (delegated to set-exe-identity.mjs). This runs for EVERY packed build
 * — first install, `youtab desktop`, the installer's --update rebuild, and a
 * dev's manual `npm run pack` — so the branded exe can never silently revert
 * to the stock "Electron" icon/name (the bug when the stamp lived only in
 * install.ps1, which the update path doesn't use).
 *
 * Windows-only: rcedit edits PE resources, irrelevant on macOS/Linux where the
 * app identity comes from the bundle Info.plist / desktop entry. Best-effort:
 * a stamp failure must never fail an otherwise-good build (worst case is the
 * stock icon, not a broken app), so we log and resolve rather than throw.
 *
 * electron-builder passes a context with:
 *   - electronPlatformName: 'win32' | 'darwin' | 'linux'
 *   - appOutDir:            the unpacked app directory for this target
 *   - packager.appInfo.productFilename: the exe basename (e.g. 'Youtab')
 */

import path from 'node:path'
import { execFileSync } from 'node:child_process'
import { createHash, createPrivateKey, sign, verify } from 'node:crypto'
import { copyFileSync, readFileSync, writeFileSync } from 'node:fs'

import { stampExeIdentity } from './set-exe-identity.mjs'

export default async function afterPack(context) {
  if (context.electronPlatformName !== 'win32') {
    return
  }

  const productName = context.packager?.appInfo?.productFilename || 'Youtab'
  const exe = path.join(context.appOutDir, `${productName}.exe`)
  const desktopRoot = path.resolve(import.meta.dirname, '..')
  if (process.env.YOUTAB_DESKTOP_STANDALONE === '1') {
    // Both proofs cover the same application version. Only a trusted packaging
    // host reads the signing key, never the Python staging process.
    const key = createPrivateKey(readFileSync(process.env.YOUTAB_RUNTIME_SIGNING_KEY_FILE))
    if (key.asymmetricKeyType !== 'ed25519') throw new Error('Expected Ed25519 runtime signer')
    const resources = path.join(context.appOutDir, 'resources')
    const guard = path.join(resources, 'desktop-runtime-guard.exe')
    copyFileSync(process.env.YOUTAB_PACK_GUARD, guard)
    const root = path.resolve(desktopRoot, '../..')
    const { YOUTAB_RUNTIME_SIGNING_KEY_FILE, ...env } = process.env
    execFileSync(process.env.YOUTAB_PACK_PYTHON, [
      '-B', path.join(root, 'scripts', 'desktop_runtime.py'),
      path.join(resources, 'runtime')
    ], { cwd: root, env, stdio: 'inherit' })
    const digest = execFileSync(guard, [], { encoding: 'utf8', env }).trim()
    if (!/^[a-f0-9]{64}$/.test(digest)) throw new Error('Invalid runtime inventory')
    const bytes = Buffer.from(JSON.stringify({
      version: context.packager.appInfo.version,
      guard: createHash('sha256').update(readFileSync(guard)).digest('hex'),
      digest
    }))
    const signature = sign(null, bytes, key)
    if (!verify(null, bytes, process.env.YOUTAB_RUNTIME_PUBLIC_KEY, signature)) {
      throw new Error('Wrong runtime signer')
    }
    writeFileSync(path.join(resources, 'runtime.json'), bytes, { flag: 'wx' })
    writeFileSync(path.join(resources, 'runtime.sig'), signature, { flag: 'wx' })
  }

  try {
    await stampExeIdentity(exe, desktopRoot)
  } catch (err) {
    // Never fail the build over a cosmetic stamp.
    console.warn(`[after-pack] exe identity stamp failed (${err.message}); Youtab.exe keeps the stock Electron icon`)
  }
}
