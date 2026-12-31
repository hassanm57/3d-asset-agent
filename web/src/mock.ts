import type { Api, Candidate, Game, Model, Request, Run, RunEvent, StageId, View } from './types'

interface Recorded {
  key: string; name: string; prompt: string; candidates: Candidate[]; views: View[]; mesh: string
  match: number; attempts: number; seconds: Record<'paint' | 'cut' | 'views' | 'shape' | 'colour', number>
  photos?: boolean; thumb?: string; max?: number; textured?: boolean; game?: Game
}

export const demo = { speed: 12, memoryTaken: false }

let recorded: Recorded[] = []
let models: Model[] = []
let runs: Run[] = []
const cancelled = new Set<string>()
const listeners = new Set<(e: RunEvent) => void>()
const emit = (e: RunEvent) => listeners.forEach(l => l(e))
const sleep = (ms: number) => new Promise(r => setTimeout(r, ms))
let n = 0
const id = (p: string) => `${p}${Date.now().toString(36)}${n++}`

const match = (r: Request) => {
  const from = r.from && models.find(m => m.id === r.from!.model)
  if (from) return recorded.find(x => x.mesh === from.mesh)!
  const p = r.prompt.toLowerCase()
  const word = (...w: string[]) => w.some(x => p.includes(x))
  const key = word('barrel', 'keg', 'cask', 'wood') ? 'barrel' : word('potion', 'bottle', 'glass', 'flask', 'vial') ? 'potion'
    : word('crate', 'box', 'chest', 'container') ? 'crate' : 'knight'
  return recorded.find(x => x.key === key)!
}

const title = (s: string) => {
  const w = s.trim().split(/[,.;]/)[0].split(/\s+/).slice(0, 5).join(' ')
  const name = w.replace(/(\s+(a|an|the|in|on|of|with|and|to|for|its?|long|very))+$/i, '')
  return name ? name[0].toUpperCase() + name.slice(1) : 'From picture'
}

function patch(run: Run, p: Partial<Run>) {
  Object.assign(run, p)
  emit({ type: 'update', id: run.id, patch: structuredClone(p) }) // a copy, as it would be over the wire
}

/** Seconds of recorded work left after the current stage. */
const after = (run: Run, s: StageId) => run.stages.slice(run.stages.indexOf(s) + 1).reduce((t, x) => t + (run.seconds[x] ?? 0), 0)

async function stage(run: Run, s: StageId, detail: (p: number) => string, onTick?: (p: number) => void) {
  const total = run.seconds[s] ?? 1
  const t0 = performance.now()
  for (;;) {
    if (cancelled.has(run.id)) throw new Error('cancelled')
    const p = Math.min(1, ((performance.now() - t0) / 1000) * demo.speed / total)
    patch(run, { stage: s, progress: p, left: total * (1 - p) + after(run, s), detail: detail(p) })
    onTick?.(p)
    if (p >= 1) return
    await sleep(120)
  }
}

async function work(run: Run) {
  const rec = match(run.request)
  const at = run.stages.indexOf(run.stage)
  const todo = (s: StageId) => run.stages.includes(s) && run.stages.indexOf(s) >= at
  try {
    if (todo('paint')) {
      const total = rec.candidates.length
      await stage(run, 'paint', p => `Painting picture ${Math.min(total, Math.floor(p * total) + 1)} of ${total}`, p => {
        const ready = Math.floor(p * total)
        while (run.candidates.length < ready) {
          const index = run.candidates.length, c = rec.candidates[index]
          const candidate: Candidate = { img: c.img, seed: c.seed }
          run.candidates.push(candidate)
          emit({ type: 'candidate', id: run.id, index, candidate })
        }
      })
    }
    if (todo('cut')) {
      await stage(run, 'cut', () => 'Removing backgrounds')
      if (run.request.image) {
        run.candidates = [{ img: run.request.image, cut: run.request.image, seed: 0, ok: true, suggested: true }]
        patch(run, { candidates: run.candidates, chosen: 0 })
      } else {
        for (const [index, candidate] of rec.candidates.entries()) {
          run.candidates[index] = candidate
          emit({ type: 'candidate', id: run.id, index, candidate })
          await sleep(110)
        }
      }
    }
    if (todo('pick') && run.chosen === null) {
      patch(run, { status: 'waiting', stage: 'pick', progress: 0, left: after(run, 'pick'), detail: 'Pick the picture to turn into 3D' })
      next()
      return
    }
    if (todo('views')) {
      patch(run, { views: [] })
      await stage(run, 'views', p => p < 0.35 ? 'Loading the view model' : `Drawing six views, step ${Math.round(((p - 0.35) / 0.65) * 50)} of 50`)
      for (const view of rec.views) {
        run.views.push(view)
        emit({ type: 'view', id: run.id, view })
        await sleep(140)
      }
    }
    if (todo('shape')) {
      await stage(run, 'shape', p => p < 0.3 ? 'Loading the shape model' : p < 0.8 ? 'Building the shape' : 'Cleaning up the mesh')
      patch(run, { mesh: rec.mesh })
    }
    await stage(run, 'colour', () => 'Painting colour onto the shape')
    await sleep(900)
    const parent = run.request.from && models.find(m => m.id === run.request.from!.model)
    const family = parent?.family ?? run.id
    const version = models.filter(m => m.family === family).length + 1
    const notes = { pick: 'Different picture', views: 'New views', shape: 'New shape', prompt: 'New prompt' }
    const model: Model = {
      id: id('m'), name: parent?.name ?? run.name, prompt: run.request.prompt, mesh: rec.mesh, polygons: run.request.polygons,
      thumb: run.views[1]?.img ?? run.candidates[0].img, match: rec.match, attempts: 1,
      seconds: run.stages.reduce((t, s) => t + (run.seconds[s] ?? 0), 0), candidates: run.candidates, chosen: run.chosen ?? 0, views: run.views,
      source: run.request.image, family, version, note: run.request.from ? notes[run.request.from.stage] : 'First version',
    }
    models.unshift(model)
    runs = runs.filter(r => r !== run)
    emit({ type: 'done', id: run.id, model })
  } catch {
    runs = runs.filter(r => r !== run)
    emit({ type: 'removed', id: run.id })
  }
  next()
}

function next() {
  if (runs.some(r => r.status === 'running')) return
  const run = runs.find(r => r.status === 'queued')
  if (!run) return
  patch(run, { status: 'running' })
  void work(run)
}

export const api: Api = {
  async models() {
    recorded = await (await fetch('demo/demo.json')).json()
    models = recorded.map(r => ({
      id: r.key, name: r.name, prompt: r.prompt, mesh: r.mesh, thumb: r.thumb ?? r.views[1].img, polygons: r.max ?? 150_000, max: r.max, textured: r.textured, game: r.game, photos: r.photos, match: r.match, attempts: r.attempts,
      seconds: Object.values(r.seconds).reduce((a, b) => a + b, 0), candidates: r.candidates, chosen: Math.max(0, r.candidates.findIndex(c => c.suggested)),
      views: r.views, family: r.key, version: 1, note: 'First version',
    }))
    return [...models]
  },
  gpu: () => demo.memoryTaken ? { totalGb: 16, freeGb: 5.1, holder: 'llama-server' } : { totalGb: 16, freeGb: 14.6 },
  subscribe(on) { listeners.add(on); return () => { listeners.delete(on) } },
  async create(request) {
    const rec = match(request)
    const parent = request.from && models.find(m => m.id === request.from!.model)
    const f = request.from?.stage
    const stages: StageId[] = f === 'shape' ? ['shape', 'colour'] : f === 'views' ? ['views', 'shape', 'colour'] : f === 'pick' ? ['pick', 'views', 'shape', 'colour']
      : request.image ? ['cut', 'views', 'shape', 'colour'] : ['paint', 'cut', 'pick', 'views', 'shape', 'colour']
    const reuse = f && f !== 'prompt' ? parent : undefined
    const run: Run = {
      id: id('r'), total: rec.candidates.length, name: parent?.name ?? title(request.prompt), request, status: 'queued', stages, stage: stages[0], progress: 0,
      seconds: { ...rec.seconds, pick: 0 }, left: 0, detail: 'Waiting for its turn',
      candidates: reuse ? [...reuse.candidates] : [], chosen: reuse && f !== 'pick' ? reuse.chosen : null, views: f === 'shape' ? [...parent!.views] : [],
    }
    run.left = stages.reduce((t, s) => t + (run.seconds[s] ?? 0), 0)
    runs.push(run)
    emit({ type: 'run', run: structuredClone(run) })
    next()
    return run.id
  },
  pick(rid, index) {
    const run = runs.find(r => r.id === rid)
    if (!run) return
    // the user is waiting on this one, so it goes ahead of runs that haven't started
    runs = [run, ...runs.filter(r => r !== run)]
    patch(run, { chosen: index, status: 'queued', stage: 'views', progress: 0, detail: 'Next in line' })
    emit({ type: 'order', ids: runs.map(r => r.id) })
    next()
  },
  cancel(rid) {
    const run = runs.find(r => r.id === rid)
    if (!run) return
    if (run.status === 'running') cancelled.add(rid)
    else { runs = runs.filter(r => r !== run); emit({ type: 'removed', id: rid }) }
  },
  reorder(ids) {
    runs.sort((a, b) => ids.indexOf(a.id) - ids.indexOf(b.id))
    emit({ type: 'order', ids: runs.map(r => r.id) })
  },
}
