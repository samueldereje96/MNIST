import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm'
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'

env.wasm.numThreads = 1
env.wasm.wasmPaths = { wasm }

const metadata = fetch('/samples.json').then(response => response.json())
const session = InferenceSession.create('/digits.onnx', { executionProviders: ['wasm'] })
let samples

export async function metrics() {
  return (await metadata).metrics
}

async function sampleData(choice) {
  const { disagreements, labels } = await metadata
  let index = choice
  if (typeof choice === 'string') {
    const exclude = Number(new URLSearchParams(choice.split('?')[1]).get('exclude'))
    const choices = disagreements.length > 1 ? disagreements.filter(i => i !== exclude) : disagreements
    if (!choices.length) throw new Error('Both models agree on every test image.')
    index = choices[Math.floor(Math.random() * choices.length)]
  }
  samples ??= fetch('/samples.gz').then(response =>
    new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
  const pixels = new Uint8Array(await samples, index * 784, 784)
  return { index, label: labels[index], pixels }
}

function preprocess(canvas) {
  const { width, height } = canvas
  const ink = canvas.getContext('2d').getImageData(0, 0, width, height).data
  let left = width, top = height, right = 0, bottom = 0
  for (let i = 0; i < width * height; i++) {
    if (!ink[i * 4 + 3]) continue
    const x = i % width, y = Math.floor(i / width)
    left = Math.min(left, x)
    top = Math.min(top, y)
    right = Math.max(right, x + 1)
    bottom = Math.max(bottom, y + 1)
  }
  if (left === width) throw new Error('Draw a digit first.')
  const scale = 20 / Math.max(right - left, bottom - top)
  const resized = document.createElement('canvas')
  resized.width = Math.max(1, Math.round((right - left) * scale))
  resized.height = Math.max(1, Math.round((bottom - top) * scale))
  const context = resized.getContext('2d')
  context.imageSmoothingQuality = 'high'
  context.drawImage(canvas, left, top, right - left, bottom - top, 0, 0, resized.width, resized.height)
  const data = context.getImageData(0, 0, resized.width, resized.height).data
  let mass = 0, x = 0, y = 0
  for (let i = 0; i < data.length / 4; i++) {
    const value = data[i * 4 + 3]
    mass += value
    x += value * (i % resized.width)
    y += value * Math.floor(i / resized.width)
  }
  const offsetX = Math.round(13.5 - x / mass)
  const offsetY = Math.round(13.5 - y / mass)
  const pixels = new Uint8Array(784)
  for (let i = 0; i < data.length / 4; i++) {
    const col = i % resized.width + offsetX
    const row = Math.floor(i / resized.width) + offsetY
    if (col >= 0 && col < 28 && row >= 0 && row < 28) pixels[row * 28 + col] = data[i * 4 + 3]
  }
  return pixels
}

function result(logits, heat) {
  const max = Math.max(...logits.data)
  const weights = Array.from(logits.data, value => Math.exp(value - max))
  const total = weights.reduce((sum, value) => sum + value, 0)
  const peak = Math.max(...Array.from(heat.data, Math.abs)) || 1
  return {
    probabilities: weights.map(value => value / total),
    heat: Array.from(heat.data, value => value / peak),
  }
}

export async function predict(choice, canvas, signal) {
  const sample = canvas ? { pixels: preprocess(canvas) } : await sampleData(choice)
  const model = await session
  signal.throwIfAborted()
  const input = Float32Array.from(sample.pixels, value => (value / 255 - 0.1307) / 0.3081)
  const { cnn, cam, mlp, shap } = await model.run({ image: new Tensor('float32', input, [1, 1, 28, 28]) })
  return { ...sample, CNN: result(cnn, cam), MLP: result(mlp, shap) }
}
