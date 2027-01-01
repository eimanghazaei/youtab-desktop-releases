import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createHash, generateKeyPairSync, sign } from 'node:crypto'
import { execFileSync } from 'node:child_process'

import { test } from 'vitest'

import {
  appendUniquePathEntries,
  bundledWindowsBackend,
  isStandaloneDesktop,
  runtimeAdmission,
  nativeWorkHashes,
  verifyRuntime,
  runtimeSystemEnv,
  buildDesktopBackendEnv,
  buildDesktopBackendPath,
  normalizeYoutabHomeRoot,
  pathEnvKey,
  POSIX_SANE_PATH_ENTRIES
} from './backend-env'

test('standalone Windows uses bundled interpreter, node and bash or fails on incomplete media', () => {
  const resources = fs.mkdtempSync(path.join(os.tmpdir(), 'desktop-resources-'))
  const root = path.join(resources, 'runtime')
  try {
    assert.equal(isStandaloneDesktop(true, 'pinned', resources), true)
    assert.equal(isStandaloneDesktop(false, 'pinned', resources), false)
    assert.equal(isStandaloneDesktop(true, '', resources), false)
    assert.equal(bundledWindowsBackend(resources, resources, ['serve'], undefined), null)
    fs.mkdirSync(root)
    assert.equal(isStandaloneDesktop(true, '', resources), true)
    assert.throws(() => bundledWindowsBackend(resources, resources, ['serve'], undefined), /Incomplete/)
  } finally {
    fs.rmSync(resources, { recursive: true, force: true })
  }
})

test('host overrides cannot inject Python modules, a remote token or a Node preload', () => {
  assert.deepEqual(runtimeSystemEnv({
    USERPROFILE: 'profile', Path: 'legacy', PYTHONPATH: 'legacy', NODE_OPTIONS: '--require x',
    YOUTAB_AGENT_DESKTOP_REMOTE_TOKEN: 'dummy', VIRTUAL_ENV: 'legacy'
  }), { USERPROFILE: 'profile' })
})

// Use the compiled guard and a disposable signing pair, never a production key.
// The tiny files only exercise inventory validation; they are never executed.
test.skipIf(!process.env.YOUTAB_PACK_GUARD)('native admission rejects substitutions and added modules', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'runtime-admission-'))
  const guard = path.join(dir, 'desktop-runtime-guard.exe')
  fs.copyFileSync(process.env.YOUTAB_PACK_GUARD!, guard)
  const put = (name:string, bytes:string | Buffer) => {
    const file = path.join(dir, name)
    fs.mkdirSync(path.dirname(file), {recursive:true})
    fs.writeFileSync(file, bytes)
  }
  for (const name of ['python/python.exe','python/python311.dll','python/python311.zip','node/node.exe','git/bin/bash.exe',
    'scripts/whatsapp-bridge/bridge.js','youtab_agent_cli/main.py']) put('runtime/' + name,'fixture')
  for (const name of ['work_provider.py','work_calculation.py','app/brain/__init__.py']) put('work-brain/' + name,'fixture')
  put('runtime/python/python311._pth', 'DLLs\npython311.zip\nLib\n.\n..\nLib\\site-packages\nimport site\n')
  const digest = execFileSync(guard, {encoding:'utf8'}).trim()
  const keys = generateKeyPairSync('ed25519')
  const key = String(keys.publicKey.export({type:'spki',format:'pem'}))
  const bytes = Buffer.from(JSON.stringify({version:'test', digest,
    guard:createHash('sha256').update(fs.readFileSync(guard)).digest('hex')}))
  put('runtime.json', bytes)
  put('runtime.sig', sign(null, bytes, keys.privateKey))
  const counts: number[] = []
  const traces: string[] = []
  const admit = runtimeAdmission(dir,'test',key, (n, total) => counts.push(n / total),
    line => traces.push(line))
  // Force stale access timestamps on real NTFS entries. Enumerating
  // directories and reading the signed payload must not count as a write.
  for (const name of ['runtime/python', 'runtime/python/python311.zip']) {
    const target = path.join(dir, name)
    fs.utimesSync(target, new Date(0), fs.statSync(target).mtime)
  }
  const pending = admit()
  assert.equal(pending, admit())
  const plan = await pending
  assert.equal(plan.digest, digest)
  assert.equal(traces.length, 1, 'read-only admission must not retry')
  assert.equal(counts.at(-1), 1)
  assert.match(traces.at(-1)!, /events=0 first=none workers=[1-9]/)
  assert.ok(!traces.join('').includes(dir))
  // Use an independent implementation and include a file spanning read buffers.
  const files = [Buffer.from('abc'), Buffer.alloc(65537, 255), Buffer.from([0, 13, 10])]
  const hashes = files.map(file => createHash('sha256').update(file).digest('hex'))
  assert.deepEqual(await nativeWorkHashes(dir, plan.guardHash, files.slice(0, 1)),
    {hashes: [hashes[0]], sha256: hashes[0]})
  assert.deepEqual(await nativeWorkHashes(dir, plan.guardHash, files),
    {hashes, sha256: createHash('sha256').update(hashes.join('')).digest('hex')})
  await assert.rejects(nativeWorkHashes(dir, 'wrong', files), /mismatch/)
  // Exercise the real native launch policy instead of constructing it in JS.
  const root = path.join(dir, 'runtime')
  const serve = ['serve', '--host', '127.0.0.1', '--port', '0']
  const backend = bundledWindowsBackend(dir, dir, serve, plan)!
  assert.equal(backend.command, guard)
  assert.deepEqual(backend.args, ['--desktop', ...serve])
  assert.equal(plan.python, 'python/python.exe')
  assert.equal(plan.prefix, '-I -B -m youtab_agent_cli.main')
  assert.throws(() => execFileSync(guard, ['--desktop', '-c', 'unexpected'], {stdio:'pipe'}),
    /invalid desktop action/)
  assert.equal(backend.bootstrap, false)
  assert.equal(backend.readyFile, true)
  assert.equal(backend.env.PYTHONPATH, root)
  assert.equal(backend.env[pathEnvKey()].split(path.delimiter)[1], path.join(root, 'node'))
  assert.ok(backend.env[pathEnvKey()].split(path.delimiter).every(entry => entry.startsWith(root + path.sep)))
  assert.equal(backend.env.YOUTAB_AGENT_GIT_BASH_PATH, path.join(root, 'git', 'bin', 'bash.exe'))
  assert.equal(admit(), pending)
  const rejected = runtimeAdmission(dir,'wrong',key)
  const failed = rejected()
  await assert.rejects(failed, /mismatch/)
  assert.equal(rejected(), failed, 'reconnect must not start another failed scan')
  put('runtime/python/python311._pth','..\\..\\legacy')
  // Wait for the OS directory notification, not for an arbitrary sleep.
  const deadline = Date.now() + 2000
  while (admit() === pending && Date.now() < deadline) await new Promise(resolve => setImmediate(resolve))
  await assert.rejects(admit(), /unexpected Python import roots/)
  put('runtime/python/python311._pth', 'DLLs\npython311.zip\nLib\n.\n..\nLib\\site-packages\nimport site\n')
  // An addition at the last progress notification must invalidate admission.
  let rewrite = true
  const raceLog: string[] = []
  const race = runtimeAdmission(dir,'test',key, (n, total) => {
    if (rewrite && total && n === total) {
      rewrite = false
      put('runtime/unexpected.py','extra')
    }
  }, line => raceLog.push(line))
  const firstScan = race()
  const accepted = await firstScan.then(() => true, error => {
    assert.match(error.message, /integrity/)
    return false
  })
  assert.equal(rewrite, false)
  assert.ok(raceLog.length > 0)
  assert.ok(!raceLog.join('').includes('unexpected.py'))
  const limit = Date.now() + 2000
  while (accepted && race() === firstScan && Date.now() < limit) await new Promise(resolve => setImmediate(resolve))
  await assert.rejects(race(), /integrity/)
  await assert.rejects(verifyRuntime(dir,'test',key), /integrity/)
  // Windows can retain an image mapping briefly after the child exits.
  // Wait only on sharing violations. The substitution must actually succeed.
  const releasedBy = Date.now() + 2000
  for (;;) {
    try {
      put('desktop-runtime-guard.exe','substituted')
      break
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EBUSY' || Date.now() >= releasedBy) throw error
      await new Promise(resolve => setTimeout(resolve, 25))
    }
  }
  await assert.rejects(verifyRuntime(dir,'test',key), /verifier mismatch/)
  put('runtime.sig',Buffer.alloc(64))
  await assert.rejects(verifyRuntime(dir,'test',key), /signature/)
})

test('desktop backend PATH adds Youtab-managed bins and missing POSIX sane entries', () => {
  const result = buildDesktopBackendPath({
    youtabHome: '/Users/test/.youtab-agent-runtime',
    venvRoot: '/Users/test/.youtab-agent-runtime/youtab-agent-runtime/venv',
    currentPath: '/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin',
    platform: 'darwin',
    pathModule: path.posix
  })

  const entries = result.split(':')
  assert.equal(entries[0], '/Users/test/.youtab-agent-runtime/node/bin')
  assert.equal(entries[1], '/Users/test/.youtab-agent-runtime/youtab-agent-runtime/venv/bin')
  assert.ok(entries.includes('/opt/homebrew/bin'), 'Apple Silicon Homebrew bin is added')
  assert.ok(entries.includes('/opt/homebrew/sbin'), 'Apple Silicon Homebrew sbin is added')
  assert.ok(entries.includes('/usr/local/sbin'), 'missing standard sbin is added')

  for (const expected of POSIX_SANE_PATH_ENTRIES) {
    assert.ok(entries.includes(expected), `${expected} should be present`)
  }
})

test('desktop backend PATH preserves first occurrence and avoids duplicates', () => {
  const result = buildDesktopBackendPath({
    youtabHome: '/Users/test/.youtab-agent-runtime',
    venvRoot: '/Users/test/.youtab-agent-runtime/youtab-agent-runtime/venv',
    currentPath: '/opt/homebrew/bin:/usr/bin:/opt/homebrew/bin:/bin',
    platform: 'darwin',
    pathModule: path.posix
  })

  const entries = result.split(':')
  assert.equal(entries.filter(entry => entry === '/opt/homebrew/bin').length, 1)
  assert.ok(
    entries.indexOf('/opt/homebrew/bin') < entries.indexOf('/opt/homebrew/sbin'),
    'existing Homebrew bin keeps its precedence over appended missing sane entries'
  )
})

test('buildDesktopBackendEnv extends PYTHONPATH and backend PATH together', () => {
  const env = buildDesktopBackendEnv({
    youtabHome: '/Users/test/.youtab-agent-runtime',
    pythonPathEntries: ['/repo/youtab-agent-runtime'],
    venvRoot: '/Users/test/.youtab-agent-runtime/youtab-agent-runtime/venv',
    currentEnv: {
      PATH: '/usr/bin:/bin',
      PYTHONPATH: '/existing/pythonpath'
    },
    platform: 'darwin',
    pathModule: path.posix
  })

  assert.equal(env.PYTHONPATH, '/repo/youtab-agent-runtime:/existing/pythonpath')
  assert.ok(
    env.PATH.startsWith(
      '/Users/test/.youtab-agent-runtime/node/bin:/Users/test/.youtab-agent-runtime/youtab-agent-runtime/venv/bin:'
    )
  )
  assert.ok(env.PATH.includes('/opt/homebrew/bin'))
})

test('buildDesktopBackendEnv forces PYTHONUTF8 unless the user set it explicitly', () => {
  const defaulted = buildDesktopBackendEnv({
    youtabHome: '/Users/test/.youtab-agent-runtime',
    currentEnv: { PATH: '/usr/bin' },
    platform: 'darwin',
    pathModule: path.posix
  })

  assert.equal(defaulted.PYTHONUTF8, '1')

  const optedOut = buildDesktopBackendEnv({
    youtabHome: '/Users/test/.youtab-agent-runtime',
    currentEnv: { PATH: '/usr/bin', PYTHONUTF8: '0' },
    platform: 'darwin',
    pathModule: path.posix
  })

  assert.equal(optedOut.PYTHONUTF8, '0')
})

test('normalizeYoutabHomeRoot maps profile homes back to the global Youtab root', () => {
  assert.equal(
    normalizeYoutabHomeRoot('/Users/test/.youtab-agent-runtime/profiles/oracle', { pathModule: path.posix }),
    '/Users/test/.youtab-agent-runtime'
  )
  assert.equal(
    normalizeYoutabHomeRoot('C:\\Users\\test\\AppData\\Local\\youtab\\profiles\\oracle', { pathModule: path.win32 }),
    'C:\\Users\\test\\AppData\\Local\\youtab'
  )
  assert.equal(
    normalizeYoutabHomeRoot('/Users/test/.youtab-agent-runtime', { pathModule: path.posix }),
    '/Users/test/.youtab-agent-runtime'
  )
})

test('Windows PATH casing and delimiter are preserved without POSIX sane entries', () => {
  const env = buildDesktopBackendEnv({
    youtabHome: 'C:\\Users\\test\\AppData\\Local\\youtab',
    pythonPathEntries: ['C:\\repo\\youtab-agent-runtime'],
    venvRoot: 'C:\\Users\\test\\AppData\\Local\\youtab\\youtab-agent-runtime\\venv',
    currentEnv: {
      Path: 'C:\\Windows\\System32;C:\\Windows',
      PYTHONPATH: 'C:\\existing\\pythonpath'
    },
    platform: 'win32',
    pathModule: path.win32
  })

  assert.equal(pathEnvKey({ Path: 'x' }, 'win32'), 'Path')
  assert.equal(env.PATH, undefined)
  assert.ok(env.Path.startsWith('C:\\Users\\test\\AppData\\Local\\youtab\\node\\bin;'))
  assert.ok(env.Path.includes('\\venv\\Scripts;'))
  assert.ok(env.Path.includes(';C:\\Windows\\System32;C:\\Windows'))
  assert.equal(env.Path.includes('/opt/homebrew/bin'), false)
})

test('appendUniquePathEntries drops empty entries and keeps first occurrence', () => {
  assert.equal(appendUniquePathEntries([':/a::/b', ['/a', '/c']], { delimiter: ':' }), '/a:/b:/c')
})

test('passes installed resources only to Windows x64', () => {
  const resourcesPath = fs.mkdtempSync(path.join(os.tmpdir(), 'cua-resources-'))
  const driver = path.join(resourcesPath, 'cua-driver')
  const build = () => buildDesktopBackendEnv({ platform: 'win32', resourcesPath, pathModule: path, currentEnv: {} })
  try {
    assert.equal(build().YOUTAB_AGENT_CUA_RESOURCES, undefined)
    fs.mkdirSync(driver)
    assert.equal(build().YOUTAB_AGENT_CUA_RESOURCES, process.arch === 'x64' ? driver : undefined)
  } finally {
    fs.rmSync(resourcesPath, { recursive: true, force: true })
  }
})

test('does not pass the Windows driver directory to non-Windows runtimes', () => {
  const env = buildDesktopBackendEnv({ platform: 'linux', resourcesPath: '/opt/app', currentEnv: {} })
  assert.equal('YOUTAB_AGENT_CUA_RESOURCES' in env, false)
})
