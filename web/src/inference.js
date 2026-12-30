const browser = import.meta.env.MODE === 'browser'

async function request(path, options) {
  const response = await fetch(path, options)
  if (!response.ok) {
    const { detail } = await response.json()
    throw new Error(detail || 'Analysis failed. Try another stroke or sample.')
  }
  return response.json()
}

export async function metrics() {
  if (browser) return (await import('./browser')).metrics()
  return request('/api/metrics')
}

export async function predict(sample, canvas, signal) {
  if (browser) return (await import('./browser')).predict(sample, canvas, signal)
  if (sample !== null) return request('/api/sample/' + sample, { signal })
  const png = canvas.toDataURL('image/png').split(',')[1]
  return request('/api/predict', {
    signal, method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ png }),
  })
}
