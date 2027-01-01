// Runtime local_command adapter. One isolated process per dictation, no network or model API.
// TinyASR WASM at dkaraush/tinyasr 39021c5, TelegramMessenger/TinyASR assets 7a22af6.
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { extname, join, resolve } from 'node:path'
import { gunzipSync } from 'node:zlib'

const [directory, input, output, language] = process.argv.slice(2)

function asset(name, sha256) {
  const bytes = readFileSync(join(directory, name))
  if (createHash('sha256').update(bytes).digest('hex') !== sha256) {
    throw new Error('Unrecognized TinyASR asset')
  }
  return name.endsWith('.gz') ? gunzipSync(bytes, { maxOutputLength: 128 << 20 }) : bytes
}

function transcribe() {
  if (language !== 'fa' || extname(input).toLowerCase() !== '.wav') {
    throw new Error('Expected Persian WAV input')
  }
  // The recorder's WebM/Opus has already been decoded by Runtime's local STT path.
  const pcm = spawnSync('ffmpeg', [
    '-nostdin', '-v', 'error', '-protocol_whitelist', 'file,pipe', '-f', 'wav', '-i', resolve(input),
    '-ac', '1', '-ar', '16000', '-f', 'f32le', 'pipe:1'
  ], { windowsHide: true, timeout: 30000, maxBuffer: 600 * 16000 * 4 })
  if (pcm.error || pcm.status !== 0 || !pcm.stdout.length || pcm.stdout.length % 4) {
    throw new Error('Invalid or oversized recording')
  }
  const wasm = asset('tinyasr.wasm', 'feaf674f85b66ff80243397f3c10f103d5eef92ffae277490601ea45af2eb0e7')
  const x = new WebAssembly.Instance(new WebAssembly.Module(wasm), {
    env: { now: () => performance.now() / 1000 }
  }).exports
  function put(bytes) {
    const ptr = x.tinyasr_alloc(bytes.length)
    new Uint8Array(x.memory.buffer, ptr, bytes.length).set(bytes)
    return ptr
  }
  const model = asset('fa.tzf.gz', '88dce8f9af55e337f325834222808017fe5764a35e5a8ac52375b4779808e71f')
  const vad = asset('silero_vad.onnx.gz', '4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13')
  const err = x.tinyasr_alloc(512)
  const weights = put(model)
  const detector = put(vad)
  const engine = x.tinyasr_load(weights, model.length, detector, vad.length, err, 512)
  x.tinyasr_dealloc(weights, model.length)
  x.tinyasr_dealloc(detector, vad.length)
  if (!engine) throw new Error('Model load failed')
  const file = x.tinyasr_file_new(engine, put(Buffer.from('fa\0')), 4, err, 512)
  if (!file) throw new Error('Decoder initialization failed')

  let text = ''
  function drain() {
    for (let p; (p = x.tinyasr_file_next(file));) {
      const buf = Buffer.from(x.memory.buffer, p)
      const words = JSON.parse(buf.toString('utf8', 0, buf.indexOf(0)))
      for (const word of words) {
        if (typeof word.text !== 'string') throw new Error('Invalid decoder output')
        text += (text && !word.join ? ' ' : '') + word.text
      }
    }
  }
  const chunkSize = 5 * 16000 * 4
  for (let i = 0; i < pcm.stdout.length; i += chunkSize) {
    const chunk = pcm.stdout.subarray(i, i + chunkSize)
    const p = put(chunk)
    x.tinyasr_file_push(file, p, chunk.length / 4)
    x.tinyasr_dealloc(p, chunk.length)
    drain()
  }
  x.tinyasr_file_finish(file)
  drain()
  x.tinyasr_file_free(file)
  x.tinyasr_free(engine)
  writeFileSync(join(output, 'transcript.txt'), text.trim(), { flag: 'wx', mode: 0o600 })
}

try {
  transcribe()
} catch {
  // Never echo the user's audio, its path or the transcript in subprocess diagnostics.
  console.error('Local Persian dictation failed. Check audio, ffmpeg and pinned TinyASR files.')
  process.exitCode = 1
}
