import { existsSync, lstatSync, readFileSync } from 'node:fs'
import { createHash, createPublicKey, verify } from 'node:crypto'
import { execFile, spawn } from 'node:child_process'
import { createInterface } from 'node:readline'
import path from 'node:path'

// Match the POSIX fallback surface used by the Python terminal environment.
// macOS apps launched from Finder/Dock often inherit only /usr/bin:/bin:/usr/sbin:/sbin,
// which misses Apple Silicon Homebrew and user-installed CLI tools such as codex.
const POSIX_SANE_PATH_ENTRIES = Object.freeze([
  '/opt/homebrew/bin',
  '/opt/homebrew/sbin',
  '/usr/local/sbin',
  '/usr/local/bin',
  '/usr/sbin',
  '/usr/bin',
  '/sbin',
  '/bin'
])

function delimiterForPlatform(platform = process.platform) {
  return platform === 'win32' ? ';' : ':'
}

function pathModuleForPlatform(platform = process.platform) {
  return platform === 'win32' ? path.win32 : path.posix
}

function pathEnvKey(env = process.env, platform = process.platform) {
  if (platform !== 'win32') {
    return 'PATH'
  }

  return Object.keys(env || {}).find(key => key.toUpperCase() === 'PATH') || 'PATH'
}

function currentPathValue(env = process.env, platform = process.platform) {
  const key = pathEnvKey(env, platform)

  return env?.[key] || ''
}

function appendUniquePathEntries(entries, { delimiter = path.delimiter } = {}) {
  const seen = new Set()
  const ordered = []

  for (const entry of entries) {
    if (!entry) {
      continue
    }

    const parts = Array.isArray(entry) ? entry : String(entry).split(delimiter)

    for (const part of parts) {
      if (!part || seen.has(part)) {
        continue
      }

      seen.add(part)
      ordered.push(part)
    }
  }

  return ordered.join(delimiter)
}

function buildDesktopBackendPath({
  youtabHome,
  venvRoot,
  currentPath = '',
  platform = process.platform,
  pathModule = pathModuleForPlatform(platform)
}: any = {}) {
  const delimiter = delimiterForPlatform(platform)
  const youtabNodeBin = youtabHome ? pathModule.join(youtabHome, 'node', 'bin') : null
  const venvBin = venvRoot ? pathModule.join(venvRoot, platform === 'win32' ? 'Scripts' : 'bin') : null
  const saneEntries = platform === 'win32' ? [] : POSIX_SANE_PATH_ENTRIES

  return appendUniquePathEntries([youtabNodeBin, venvBin, currentPath, saneEntries], { delimiter })
}

function normalizeYoutabHomeRoot(youtabHome, { pathModule = pathModuleForPlatform(process.platform) }: any = {}) {
  if (!youtabHome) {
    return youtabHome
  }

  const resolved = pathModule.resolve(String(youtabHome))
  const parent = pathModule.dirname(resolved)

  if (pathModule.basename(parent).toLowerCase() === 'profiles') {
    return pathModule.dirname(parent)
  }

  return resolved
}

function buildDesktopBackendEnv({
  youtabHome,
  pythonPathEntries = [],
  resourcesPath = process.resourcesPath,
  venvRoot,
  currentEnv = process.env,
  platform = process.platform,
  pathModule = pathModuleForPlatform(platform)
}: any = {}): Record<string, string> {
  const delimiter = delimiterForPlatform(platform)
  const currentPythonPath = currentEnv?.PYTHONPATH || ''
  const key = pathEnvKey(currentEnv, platform)

  const cua = platform === 'win32' && resourcesPath && process.arch === 'x64'
    ? pathModule.join(resourcesPath, 'cua-driver') : null
  return {
    ...(cua && existsSync(cua) ? { YOUTAB_AGENT_CUA_RESOURCES: cua } : {}),
    PYTHONPATH: appendUniquePathEntries([...pythonPathEntries, currentPythonPath], { delimiter }),
    // Force PEP 540 UTF-8 mode in the spawned Python backend so its stdio and
    // subprocess defaults are UTF-8 even on non-UTF-8 Windows locales (GBK,
    // cp1252, ...). youtab_bootstrap sets this inside the child too, but only
    // after import — anything emitted earlier (interpreter startup errors,
    // pre-bootstrap tracebacks) still decodes with the locale default without
    // this. User's explicit setting wins. Re-port of PR #56499 (echoriver89).
    PYTHONUTF8: currentEnv?.PYTHONUTF8 ?? '1',
    [key]: buildDesktopBackendPath({
      youtabHome,
      venvRoot,
      currentPath: currentPathValue(currentEnv, platform),
      platform,
      pathModule
    })
  }
}

// esbuild injects this constant into the main process. It cannot be replaced
// by a profile, an environment variable or an unsigned file beside the app.
declare const __RUNTIME_PUBLIC_KEY__: string
export const runtimeKey = typeof __RUNTIME_PUBLIC_KEY__ === 'string' ? __RUNTIME_PUBLIC_KEY__ : ''

// Keep this decision independent of inherited environment variables. A
// signed build stays standalone even after the entire payload disappears.
export function isStandaloneDesktop(customer: boolean, key: string, resources: string) {
  return customer && Boolean(key || existsSync(path.join(resources, 'runtime')) ||
    existsSync(path.join(resources, 'runtime.sig')))
}

// Keep credentials, Python startup hooks and host PATH out of the verifier.
// Windows needs SystemRoot for the loader and TEMP for normal OS operations.
export function runtimeSystemEnv(source = process.env) {
  const allowed = /^(SystemRoot|windir|TEMP|TMP|USERPROFILE|APPDATA|LOCALAPPDATA|PROGRAMDATA|COMSPEC|USERNAME|COMPUTERNAME|HOMEDRIVE|HOMEPATH|NUMBER_OF_PROCESSORS|PROCESSOR_ARCHITECTURE)$/i
  return Object.fromEntries(Object.entries(source).filter(([key]) => allowed.test(key)))
}

// The signed record binds the native verifier before it can execute. A
// successful exit alone is insufficient: compare its full inventory digest.
type ScanProgress = (checked: number, total: number) => void

function signedRuntime(resources: string, version: string, publicKey: string) {
  const key = createPublicKey(publicKey)
  const read = (file: string, limit: number) => {
    const target = path.join(resources, file)
    const stat = lstatSync(target)
    if (!stat.isFile() || stat.size > limit) throw new Error('Invalid runtime file')
    return readFileSync(target)
  }
  const bytes = read('runtime.json', 4096)
  if (key.asymmetricKeyType !== 'ed25519' || !verify(null, bytes, key, read('runtime.sig', 64))) {
    throw new Error('Invalid runtime signature')
  }
  const record = JSON.parse(bytes.toString('utf8'))
  const guard = 'desktop-runtime-guard.exe'
  if (record.version !== version || typeof record.digest !== 'string' ||
      !/^[a-f0-9]{64}$/.test(record.digest) ||
      record.guard !== createHash('sha256').update(read(guard, 32 * 1024 * 1024)).digest('hex')) {
    throw new Error('Runtime version or verifier mismatch')
  }
  return { guard, record }
}

export async function verifyRuntime(resources: string, version: string, publicKey: string, progress?: ScanProgress) {
  const started = performance.now()
  const { guard, record } = signedRuntime(resources, version, publicKey)
  const checked = performance.now()
  // Large installations can make steady progress past a fixed startup
  // deadline. Stop on stalled reads and retain an absolute safety limit.
  const { stdout, stderr } = await new Promise<{stdout:string, stderr:string}>((resolve, reject) => {
    let checked = 0
    let total = 0
    let stalled = false
    const child = execFile(path.join(resources, guard), ['--admit', record.digest], {
      cwd: resources, env: runtimeSystemEnv(), windowsHide: true, timeout: 3600000, maxBuffer: 65536
    }, (error, stdout, stderr) => {
      clearTimeout(timer)
      if (stalled || child.killed) return reject(new Error('Verification timed out'))
      if (error) return reject(error)
      resolve({ stdout, stderr })
    })
    const timer = setTimeout(() => {
      stalled = true
      child.kill()
    }, 300000)
    // Only the signed guard writes these counters. Partial lines, repeated
    // counters and unrelated diagnostic messages cannot extend the deadline.
    createInterface({input: child.stderr!}).on('line', line => {
      const match = /^checked=(\d{1,8})\/(\d{1,8})$/.exec(line)
      if (!match) return
      const next = Number(match[1])
      const count = Number(match[2])
      if (next <= checked || next > count || (total && total !== count)) return
      checked = next
      total = count
      timer.refresh()
      progress?.(checked, total)
    })
  })
  // The verifier emits a fixed protocol. Reject unknown versions, extra
  // arguments and path overrides before any value reaches a child process.
  const [digest, python, bash, search, prefix, ...extra] = stdout.trimEnd().split(/\r?\n/)
  if (digest !== record.digest || extra.length || python !== 'python/python.exe' ||
      bash !== 'git/bin/bash.exe' || search !== 'python;node;git/cmd;git/bin' ||
      prefix !== '-I -B -m youtab_agent_cli.main') throw new Error('Invalid runtime launch policy')
  // Accept timings only. Never copy arbitrary subprocess output to the desktop log.
  const timings = stderr.split(/\r?\n/).filter(line =>
    /^(inventory_ms=\d+ files=\d+|io_ms=\d+ sha_ms=\d+(?: open_ms=\d+ max_open_ms=\d+)?)$/.test(line)).join(' ')
  return Object.freeze({ timings, manifestMs: Math.round(checked-started), guardMs: Math.round(performance.now()-checked), digest, python, bash, search, prefix, guardHash: record.guard as string })
}

// Recheck the helper before sending private bytes. Only lengths travel
// through argv. The child never needs a path to the user's files.
export async function nativeWorkHashes(resources: string, guardHash: string, files: Uint8Array[]) {
  const guard = path.join(resources, 'desktop-runtime-guard.exe')
  const stat = lstatSync(guard)
  if (!stat.isFile() || stat.size > 32 * 1024 * 1024 ||
      createHash('sha256').update(readFileSync(guard)).digest('hex') !== guardHash) {
    throw new Error('Work verifier mismatch')
  }
  return new Promise<{hashes:string[], sha256:string}>((resolve, reject) => {
    const child = execFile(guard, ['--work-hashes', ...files.map(file => String(file.byteLength))],
      {cwd: resources, env: runtimeSystemEnv(), windowsHide: true, timeout: 15000, maxBuffer: 512},
      (error, stdout) => {
        const parts = stdout.trim().split(' ')
        if (error || parts.length !== (files.length === 1 ? 1 : files.length + 1) ||
            parts.some(value => !/^[a-f0-9]{64}$/.test(value))) {
          reject(new Error('Invalid attachment digest'))
          return
        }
        resolve({hashes: parts.slice(0, files.length), sha256: parts[parts.length - 1]})
      })
    const pipe = child.stdin!
    pipe.on('error', reject)
    for (const file of files) pipe.write(file)
    pipe.end()
  })
}

// Start the signed guard before reading the inventory. The Windows watcher
// reports writes, attributes, ACLs and namespace changes, not our own reads.
// A crash, overflow or missing acknowledgement invalidates the entire plan.
function observeRuntime(resources: string, version: string, key: string, changed: (lost: boolean) => void) {
  const { guard, record } = signedRuntime(resources, version, key)
  const child = spawn(path.join(resources, guard), ['--observe'], {
    env: runtimeSystemEnv(), cwd: resources, windowsHide: true, stdio: ['pipe', 'pipe', 'ignore']
  })
  let stopped = false
  let pending: { expected: string, resolve: () => void, reject: (err: Error) => void } | undefined
  function stop() {
    if (stopped) return
    stopped = true
    pending?.reject(new Error('Runtime watcher unavailable'))
    pending = undefined
    child.stdin.destroy()
    if (child.exitCode === null) child.kill()
  }
  function lost() {
    if (stopped) return
    stop()
    changed(true)
  }
  function expect(expected: string) {
    return new Promise<void>((resolve, reject) => {
      if (stopped || pending) return reject(new Error('Runtime watcher unavailable'))
      const timer = setTimeout(lost, 30000)
      pending = {
        expected,
        resolve: () => { clearTimeout(timer); resolve() },
        reject: err => { clearTimeout(timer); reject(err) }
      }
    })
  }
  const armed = expect('armed')
  child.once('error', lost)
  child.once('exit', lost)
  child.stdin.on('error', lost)
  child.stdout.on('error', lost)
  const lines = createInterface({input: child.stdout})
  lines.on('close', lost)
  lines.on('line', line => {
    if (line === 'changed') return changed(false)
    if (!pending || line !== pending.expected) return lost()
    pending.resolve()
    pending = undefined
  })
  return {
    armed, stop, guardHash: record.guard as string,
    async barrier() {
      const active = expect('active')
      if (!stopped) child.stdin.write('barrier\n')
      await active
    }
  }
}

export function runtimeAdmission(resources: string, version: string, publicKey: string, progress?: ScanProgress,
  trace?: (message: string) => void) {
  let current: ReturnType<typeof verifyRuntime> | undefined
  return () => {
    if (current) return current
    let generation = 0
    let broken = false
    let settled = false
    let firstEvent = 'none'
    let started = performance.now()
    const invalidate = (lost: boolean) => {
      if (firstEvent === 'none') firstEvent = (lost ? 'lost@' : 'change@') +
        Math.round(performance.now() - started) + 'ms'
      broken ||= lost
      generation++
      if (settled) {
        watcher?.stop()
        if (current === pending) current = undefined
      }
    }
    let watcher: ReturnType<typeof observeRuntime> | undefined
    const pending = (async () => {
      try {
        watcher = observeRuntime(resources, version, publicKey, invalidate)
        await watcher.armed
        for (let attempt = 0; attempt < 2; attempt++) {
          firstEvent = 'none'
          started = performance.now()
          const start = generation
          // Repeat signature and executable checks once coverage is active.
          const plan = await verifyRuntime(resources, version, publicKey, progress)
          await watcher.barrier()
          if (broken || plan.guardHash !== watcher.guardHash) throw new Error('Runtime watcher failed')
          // Log both attempts. The accepted plan alone hides the cold pass.
          if (trace) {
            let open = 0, io = 0, sha = 0, longest = 0, workers = 0
            for (const m of plan.timings.matchAll(/io_ms=(\d+) sha_ms=(\d+) open_ms=(\d+) max_open_ms=(\d+)/g)) {
              io += Number(m[1])
              sha += Number(m[2])
              open += Number(m[3])
              longest = Math.max(longest, Number(m[4]))
              workers++
            }
            trace('attempt=' + (attempt + 1) + ' guard_ms=' + plan.guardMs +
              ' events=' + (generation - start) + ' first=' + firstEvent +
              ' workers=' + workers + ' sum_open_ms=' + open + ' sum_read_ms=' + (io - open) +
              ' sum_sha_ms=' + sha + ' max_open_ms=' + longest)
          }
          if (start === generation) return plan
          // The digest matched but the filesystem reported a concurrent
          // change. Discard the whole result and require a new stable scan.
          if (!attempt) progress?.(0, 0)
        }
        throw new Error('Runtime changed during verification')
      } catch (error) {
        watcher?.stop()
        throw error
      } finally {
        settled = true
      }
    })()
    current = pending
    return pending
  }
}

// A standalone installation supplies its own interpreter and bridge binaries.
// Never silently repair a damaged bundle with executables from the host PATH.
export function bundledWindowsBackend(resourcesPath: string, youtabHome: string, args: string[],
  plan: Awaited<ReturnType<typeof verifyRuntime>> | undefined) {
  const root = path.join(resourcesPath, 'runtime')
  if (!existsSync(root)) return null
  if (!plan) throw new Error('Incomplete desktop runtime admission')
  const env = buildDesktopBackendEnv({ youtabHome, resourcesPath })
  const key = pathEnvKey()
  env[key] = plan.search.split(';').map(dir => path.join(root, dir)).join(path.delimiter)
  return {
    kind: 'python',
    label: 'Bundled Youtab runtime',
    standalone: true,
    // The pinned serve build atomically publishes its bound port. This also
    // works if Windows delivers stdout before the stream listener attaches.
    readyFile: true,
    // Electron owns the supervisor PID. Rust rejects arbitrary CLI actions
    // and Windows tears down the backend tree if the supervisor is killed.
    command: path.join(resourcesPath, 'desktop-runtime-guard.exe'),
    args: ['--desktop', ...args],
    env: { ...env, PYTHONNOUSERSITE: '1', PYTHONPATH: root, PYTHONHOME: '',
      YOUTAB_STANDALONE: '1', YOUTAB_AGENT_DISABLE_LAZY_INSTALLS: '1',
      YOUTAB_AGENT_GIT_BASH_PATH: path.join(root, plan.bash) },
    root, bootstrap: false, shell: false
  }
}

export {
  appendUniquePathEntries,
  buildDesktopBackendEnv,
  buildDesktopBackendPath,
  delimiterForPlatform,
  normalizeYoutabHomeRoot,
  pathEnvKey,
  POSIX_SANE_PATH_ENTRIES
}
