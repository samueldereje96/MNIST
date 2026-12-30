import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ArrowUpRight, Grid2X2, Info, Moon, Sun, X } from 'lucide-react'
import '@fontsource-variable/space-grotesk'
import '@fontsource-variable/jetbrains-mono'
import Drawing, { paint } from './Drawing'
import './style.css'

const models = {
  CNN: { name: 'Convolutional network', method: 'Grad-CAM', description: 'Two convolutional layers learn local shapes and their positions.' },
  MLP: { name: 'Multilayer perceptron', method: 'SHAP', description: 'Three hidden layers process the 784 pixels as a flat vector.' },
}

function percent(value) {
  if (value > 0 && value < 0.0001) return '<0.01%'
  if (value > 0.9999) return '>99.99%'
  return (value * 100).toFixed(2) + '%'
}

function Prediction({ model, result, pixels }) {
  const { name, method } = models[model]
  const probabilities = result?.probabilities
  const winner = probabilities?.indexOf(Math.max(...probabilities))
  return <section className="card prediction">
    <div className="heading"><h2>{model}</h2><small>{name}</small></div>
    <div className="summary">
      <div className="digit">
        <strong>{winner ?? '?'}</strong>
        <span>{probabilities ? percent(probabilities[winner]) : '...'}</span>
      </div>
      <figure>
        <canvas width="28" height="28" aria-label={method + ' heatmap'}
          ref={node => {
            if (!node) return
            if (result) paint(node, pixels, result.heat)
            else node.getContext('2d').clearRect(0, 0, 28, 28)
          }} />
        <figcaption>{method}</figcaption>
      </figure>
    </div>
    <h3>Softmax probabilities</h3>
    <ol>
      {Array.from({ length: 10 }, (_, digit) =>
        <li key={digit} className={digit === winner ? 'winner' : ''}>
          <span>{digit}</span>
          <div className="track"><div style={{ width: (probabilities?.[digit] ?? 0) * 100 + '%' }} /></div>
          <span>{probabilities ? percent(probabilities[digit]) : '...'}</span>
        </li>
      )}
    </ol>
  </section>
}

function Compare() {
  const [result, setResult] = useState(null)
  const [status, setStatus] = useState('')
  const request = useRef(null)

  async function analyze(sample, png) {
    request.current?.abort()
    setResult(null)
    setStatus('')
    if (sample === null && !png) return
    const controller = new AbortController()
    request.current = controller
    setStatus('Analyzing…')
    try {
      const response = await fetch(sample === null ? '/api/predict' : '/api/sample/' + sample, {
        signal: controller.signal,
        ...(png && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ png }) }),
      })
      if (!response.ok) {
        if (response.status === 404) {
          const { detail } = await response.json()
          if (!controller.signal.aborted) setStatus(detail)
          return
        }
        throw new Error()
      }
      const data = await response.json()
      if (!controller.signal.aborted) {
        setResult(data)
        setStatus('')
      }
    } catch {
      if (!controller.signal.aborted) setStatus('Analysis failed. Try another stroke or sample.')
    }
  }

  useEffect(() => {
    analyze(18)
    return () => request.current?.abort()
  }, [])

  return <>
    <span role="status">{status}</span>
    <div className="workspace">
      <Drawing result={result} pending={status === 'Analyzing…'}
        onChange={png => analyze(null, png)} onSample={sample => analyze(sample)} />
      {Object.keys(models).map(model =>
        <Prediction key={model} model={model} result={result?.[model]} pixels={result?.pixels} />)}
    </div>
    <div className="legend">
      <span><i />Favors the predicted digit</span>
      <span><i className="blue" />Counts against the predicted digit (SHAP)</span>
      <p>Each heatmap uses its own color scale.</p>
    </div>
  </>
}

function ModelDetails() {
  const dialog = useRef(null)
  const [metrics, setMetrics] = useState(null)
  function open() {
    dialog.current.showModal()
    if (!metrics) {
      fetch('/api/metrics').then(response => response.json()).then(setMetrics).catch(() => setMetrics(false))
    }
  }
  return <>
    <button aria-label="Model details" title="Model details" onClick={open}><Info /></button>
    <dialog ref={dialog} aria-labelledby="details-title">
      <div className="heading">
        <h2 id="details-title">Model details</h2>
        <button aria-label="Close model details" onClick={() => dialog.current.close()}><X /></button>
      </div>
      <p>Results on 10,000 MNIST test images after 10 training epochs.</p>
      {metrics === false && <p role="alert">Metrics unavailable.</p>}
      <div className="models">
      {Object.entries(models).map(([model, info]) => <section className="card" key={model}>
        <h2>{model} · {info.name}</h2>
        <p>{info.description}</p>
        <dl>{Object.entries(metrics?.[model] ?? {}).map(([label, value]) =>
          <div key={label}><dt>{label}</dt><dd>{percent(value)}</dd></div>)}</dl>
        <h3>{info.method}</h3>
        <p>{model === 'CNN'
          ? 'Grad-CAM uses gradients from the final convolution to highlight regions that support the predicted digit.'
          : 'Deep SHAP compares the input with 64 training images to estimate how each pixel raises or lowers the predicted digit’s score.'}</p>
      </section>)}
      </div>
    </dialog>
  </>
}

function App() {
  const [dark, setDark] = useState(() => localStorage.theme
    ? localStorage.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches)
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
  }, [dark])
  return <>
    <header><div className="bar">
      <span className="brand"><Grid2X2 />MNIST</span>
      <h1>Digit Recognition</h1>
      <a className="github" href="https://github.com/samueldereje96/MNIST" aria-label="MNIST on GitHub">GitHub <ArrowUpRight /></a>
      <ModelDetails />
      <button aria-label={dark ? 'Use light theme' : 'Use dark theme'} onClick={() => {
        localStorage.theme = dark ? 'light' : 'dark'
        setDark(!dark)
      }}>{dark ? <Sun /> : <Moon />}</button>
    </div></header>
    <main><Compare /></main>
  </>
}

createRoot(document.getElementById('root')).render(<App />)
