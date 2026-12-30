import { useEffect, useRef, useState } from 'react'
import { ChevronDown, GitCompare, Shuffle, Trash2, Undo2 } from 'lucide-react'

export function paint(canvas, pixels, heat) {
  const context = canvas.getContext('2d')
  const image = context.createImageData(28, 28)
  pixels.forEach((value, index) => {
    const ink = 255 - value
    const strength = Math.abs(heat?.[index] ?? 0)
    const color = heat?.[index] < 0 ? [39, 107, 218] : [244, 101, 39]
    const opacity = Math.sqrt(strength) * 0.88
    const rgb = color.map(channel => ink * (1 - opacity) + channel * opacity)
    image.data.set([...rgb, 255], index * 4)
  })
  context.putImageData(image, 0, 0)
}

function SamplePicker({ disabled, onSelect }) {
  const [open, setOpen] = useState(false)
  const picker = useRef(null)
  const trigger = useRef(null)

  useEffect(() => {
    if (!open) return
    function dismiss(event) {
      if (!picker.current.contains(event.target)) setOpen(false)
    }
    document.addEventListener('pointerdown', dismiss)
    return () => document.removeEventListener('pointerdown', dismiss)
  }, [open])

  function select(choice) {
    setOpen(false)
    trigger.current.focus()
    onSelect(choice)
  }

  return <div className="picker" ref={picker}
    onBlur={event => {
      if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false)
    }}
    onKeyDown={event => {
      if (event.key === 'Escape') {
        setOpen(false)
        trigger.current.focus()
      }
    }}>
    <button ref={trigger} className="primary" disabled={disabled} aria-expanded={open}
      onClick={() => setOpen(!open)}>Sample <ChevronDown /></button>
    {open && <div className="options">
      <button onClick={() => select(Math.floor(Math.random() * 10000))}><Shuffle />Random sample</button>
      <button onClick={() => select('disagreement')}><GitCompare />Disagreements</button>
    </div>}
  </div>
}

export default function Drawing({ result, pending, onChange, onSample }) {
  const sample = result?.index ?? null
  const canvas = useRef(null)
  const stroke = useRef(null)
  const [history, setHistory] = useState([])
  const [drawing, setDrawing] = useState(false)

  function point(event) {
    const bounds = canvas.current.getBoundingClientRect()
    return [(event.clientX - bounds.left) * 280 / bounds.width,
      (event.clientY - bounds.top) * 280 / bounds.height]
  }

  function start(event) {
    if (stroke.current || event.button !== 0) return
    const surface = canvas.current
    const context = surface.getContext('2d')
    surface.setPointerCapture(event.pointerId)
    setHistory(previous => [...previous.slice(-19), {
      image: context.getImageData(0, 0, 280, 280), sample, blank: previous.length === 0,
    }])
    onChange(null)
    setDrawing(true)
    const [x, y] = point(event)
    stroke.current = { id: event.pointerId, x, y }
    context.lineWidth = 19
    context.lineCap = 'round'
    context.beginPath()
    context.moveTo(x, y)
    context.lineTo(x, y)
    context.stroke()
  }

  function move(event) {
    if (stroke.current?.id !== event.pointerId) return
    const context = canvas.current.getContext('2d')
    const [x, y] = point(event)
    context.beginPath()
    context.moveTo(stroke.current.x, stroke.current.y)
    context.lineTo(x, y)
    context.stroke()
    stroke.current = { id: event.pointerId, x, y }
  }

  function finish(event) {
    if (stroke.current?.id !== event.pointerId) return
    stroke.current = null
    setDrawing(false)
    submit()
  }

  function submit() {
    onChange(canvas.current.toDataURL('image/png').split(',')[1])
  }

  function clear() {
    canvas.current.getContext('2d').clearRect(0, 0, 280, 280)
    setHistory([])
    onChange(null)
  }

  function undo() {
    const last = history.at(-1)
    canvas.current.getContext('2d').putImageData(last.image, 0, 0)
    setHistory(history.slice(0, -1))
    if (last.sample !== null) onSample(last.sample)
    else if (last.blank) onChange(null)
    else submit()
  }

  function selectSample(choice) {
    clear()
    if (choice === 'disagreement' && sample !== null) {
      onSample('disagreement?exclude=' + sample)
    } else {
      onSample(choice)
    }
  }

  return <section className="card drawing">
    <div className="heading">
      <h2>{sample === null ? 'Draw a digit' : <>MNIST label <strong>{result.label}</strong></>}</h2>
      <div className="preview">
        <span>28 × 28</span>
        <canvas width="28" height="28" aria-label="Model input"
          ref={node => {
            if (!node) return
            if (result) paint(node, result.pixels)
            else node.getContext('2d').clearRect(0, 0, 28, 28)
          }} />
      </div>
    </div>
    <div className="grid">
      {sample !== null && result && <canvas className="sample" width="28" height="28"
        ref={node => node && paint(node, result.pixels)} />}
      <canvas ref={canvas} className="pad" width="280" height="280" aria-label="Draw a digit from 0 to 9"
        onPointerDown={start} onPointerMove={move} onPointerUp={finish}
        onPointerCancel={finish} onLostPointerCapture={finish} />
    </div>
    <div className="controls">
      <button disabled={drawing || !history.length} onClick={undo}><Undo2 />Undo</button>
      <button disabled={drawing || (!history.length && sample === null)} onClick={clear}><Trash2 />Clear</button>
      <SamplePicker disabled={drawing || pending} onSelect={selectSample} />
    </div>
  </section>
}
