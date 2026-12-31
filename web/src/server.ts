import type { Api, Gpu, RunEvent } from './types'

/** The real job server on the GPU PC (server/app.py), reached through the dev server's proxy. */
let gpu: Gpu = { totalGb: 16, freeGb: 16 }
const listeners = new Set<(e: RunEvent) => void>()
const emit = (e: RunEvent) => listeners.forEach(l => l(e))
const post = (url: string, body: unknown) => fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })

async function poll() {
  try {
    const res = await fetch('api/gpu')
    if (res.ok) { gpu = await res.json(); emit({ type: 'gpu', gpu }) }
  } catch { /* server away: keep the last figures */ }
}

let es: EventSource | null = null
function connect() {
  es = new EventSource('api/events')
  es.onmessage = m => emit(JSON.parse(m.data) as RunEvent)
  // EventSource reconnects by itself; the server then sends every current run again, and the store
  // replaces its copies. Models finished while away come back with a fresh list.
  let first = true
  es.onopen = async () => {
    if (!first) emit({ type: 'models', models: await (await fetch('api/models')).json() })
    first = false
  }
}

export const api: Api = {
  async models() {
    void poll()
    setInterval(poll, 4000)
    const res = await fetch('api/models')
    if (!res.ok) throw new Error(`The GPU PC's server answered ${res.status}`)
    return res.json()
  },
  gpu: () => gpu,
  subscribe(on) {
    listeners.add(on)
    if (!es) connect()
    return () => { listeners.delete(on) }
  },
  async create(r) {
    if (r.image) throw new Error('Making a model from your own picture is not on the server yet')
    const res = await post('api/runs', r)
    if (!res.ok) throw new Error((await res.json().catch(() => null))?.detail ?? `Server answered ${res.status}`)
    return (await res.json()).id
  },
  pick(id, index) { void post(`api/runs/${id}/pick`, { index }) },
  cancel(id) { void fetch(`api/runs/${id}`, { method: 'DELETE' }) },
  reorder(ids) { void post('api/order', { ids }) },
}
