import { create } from 'zustand'
import { api } from './api'
import type { Gpu, Model, Request, Run, RunEvent, Settings } from './types'

export type Surface = 'colour' | 'clay' | 'wire'
export type Light = 'studio' | 'daylight' | 'side' | 'even'
export const DEFAULTS: Settings = { pictures: 6, seed: null, avoid: '', viewSteps: 50, detail: 'standard' }

interface Draft { prompt: string; image?: string; polygons: number; settings: Settings; branch?: string }
interface State {
  ready: boolean; models: Model[]; runs: Run[]; gpu: Gpu; offline: string | null
  focus: { kind: 'model' | 'run'; id: string } | null
  surface: Surface; light: Light; spin: boolean; compare: string | null
  polygons: Record<string, number>; fixedPolygons: boolean
  lod: Record<string, number>; hulls: boolean
  draft: Draft; toast: string | null; fresh: string | null
  set: (p: Partial<State>) => void
  edit: (p: Partial<Draft>) => void
  submit: () => void
  redo: (m: Model, stage: 'pick' | 'views' | 'shape') => void
  say: (t: string) => void
}

let timer = 0
export const useStore = create<State>((set, get) => ({
  ready: false, models: [], runs: [], gpu: api.gpu(), offline: null, focus: null,
  surface: 'colour', light: 'studio', spin: false, compare: null, polygons: {}, fixedPolygons: false, lod: {}, hulls: false,
  draft: { prompt: '', polygons: 20_000, settings: DEFAULTS }, toast: null, fresh: null,
  set: p => set(p),
  edit: p => set(s => ({ draft: { ...s.draft, ...p } })),
  async submit() {
    const { draft, runs, focus } = get()
    if (!draft.prompt.trim() && !draft.image) return
    const request: Request = {
      prompt: draft.prompt.trim(), image: draft.image, polygons: draft.polygons, settings: draft.settings,
      ...(draft.branch ? { from: { model: draft.branch, stage: 'prompt' as const } } : {}),
    }
    let id: string
    try { id = await api.create(request) } catch (e) { get().say((e as Error).message); return }
    set({ draft: { ...draft, prompt: '', image: undefined, branch: undefined }, compare: null })
    ;(document.activeElement as HTMLElement | null)?.blur() // so 1 to 6 and Enter reach the pictures
    // jump to the new run unless another one is already on screen
    if (!(focus?.kind === 'run' && runs.some(r => r.id === focus.id))) set({ focus: { kind: 'run', id } })
    else get().say('Added to the queue')
  },
  async redo(m, stage) {
    let id: string
    try { id = await api.create({ prompt: m.prompt, image: m.source, polygons: get().polygons[m.id] ?? m.polygons, settings: DEFAULTS, from: { model: m.id, stage } }) }
    catch (e) { get().say((e as Error).message); return }
    set({ focus: { kind: 'run', id }, compare: null })
  },
  say(t) { clearTimeout(timer); set({ toast: t }); timer = window.setTimeout(() => set({ toast: null }), 2600) },
}))

function apply(e: RunEvent) {
  const upd = (id: string, f: (r: Run) => Run) => useStore.setState(s => ({ runs: s.runs.map(r => r.id === id ? f(r) : r) }))
  switch (e.type) {
    case 'run': useStore.setState(s => ({ runs: s.runs.some(r => r.id === e.run.id) ? s.runs.map(r => r.id === e.run.id ? e.run : r) : [...s.runs, e.run] })); break
    case 'gpu': useStore.setState({ gpu: e.gpu }); break
    case 'models': useStore.setState(s => ({ models: e.models, runs: s.runs.filter(r => !e.models.some(m => (m as Model & { job?: string }).job === r.id)) })); break
    case 'update': upd(e.id, r => ({ ...r, ...e.patch })); break
    case 'candidate': upd(e.id, r => { const c = [...r.candidates]; c[e.index] = e.candidate; return { ...r, candidates: c } }); break
    case 'view': upd(e.id, r => r.views.some(v => v.az === e.view.az) ? r : { ...r, views: [...r.views, e.view] }); break
    case 'order': useStore.setState(s => ({ runs: [...s.runs].sort((a, b) => e.ids.indexOf(a.id) - e.ids.indexOf(b.id)) })); break
    case 'removed': useStore.setState(s => ({
      runs: s.runs.filter(r => r.id !== e.id),
      focus: s.focus?.id === e.id ? (s.models[0] ? { kind: 'model', id: s.models[0].id } : null) : s.focus,
    })); break
    case 'done': {
      const on = useStore.getState().focus?.id === e.id
      useStore.setState(s => ({
        runs: s.runs.filter(r => r.id !== e.id), models: [e.model, ...s.models.filter(m => m.id !== e.model.id)],
        polygons: { ...s.polygons, [e.model.id]: e.model.polygons },
        ...(on ? { focus: { kind: 'model' as const, id: e.model.id }, surface: 'colour' as const, fresh: e.model.id } : {}),
      }))
      if (!on) useStore.getState().say(`${e.model.name} is ready`)
    }
  }
}

export async function start() {
  api.subscribe(apply)
  let models: Model[]
  try { models = await api.models() } catch (e) {
    useStore.setState({ ready: true, offline: (e as Error).message })
    return
  }
  useStore.setState({ models, ready: true, focus: models[0] ? { kind: 'model', id: models[0].id } : null })
}
