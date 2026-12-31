import { ArrowDown, ArrowUp, Check, Columns2, Download, Plus, Rotate3d, X } from 'lucide-react'
import { useEffect, useRef, useState, type RefObject } from 'react'
import type { BufferGeometry } from 'three'
import { Composer } from './Composer'
import { original, saveFile, toGlb } from './mesh'
import { api, demo, live } from './api'
import { RunStage } from './RunStage'
import { useStore, type Light, type Surface } from './store'
import type { Model, Run } from './types'
import { minutes, PolygonField, PolygonSlider, Popover, PRESETS, Segmented } from './ui'
import { Viewer } from './Viewer'

/** What the main view shows: an engine-ready model shows its chosen LOD file as made, others the live slider. */
const shownOf = (m: Model, lod: Record<string, number>, polygons: Record<string, number>) => {
  const L = m.game?.lods[lod[m.id] ?? 0]
  return L ? { url: L.mesh, triangles: L.triangles } : { url: m.mesh, triangles: polygons[m.id] ?? m.polygons }
}
const metres = (x: number) => `${x.toFixed(2)} m`

function GameReady({ model }: { model: Model }) {
  const { lod, hulls, set, say } = useStore()
  const g = model.game!, i = lod[model.id] ?? 0, L = g.lods[i]
  const [open, setOpen] = useState(false)
  const passed = g.checks.filter(c => c.ok).length
  const file = (f: string) => `${model.name.replace(/\W+/g, '_')}_${f}.glb`
  const get = async (url: string, name: string) => {
    try { await saveFile(name, await original(url)); say(`${name} saved`) } catch { say('The file was not saved. Try again.') }
  }
  useEffect(() => setOpen(false), [model.id])
  return <>
    <section>
      <h2>Detail level</h2>
      <Segmented label="Detail level" value={String(i)} options={g.lods.map((_, k) => [String(k), `LOD${k}`] as [string, string])}
        onChange={v => set({ lod: { ...lod, [model.id]: +v } })} />
      <dl className="facts">
        <div><dt>Triangles</dt><dd>{L.triangles.toLocaleString()}</dd></div>
        <div><dt>Textures</dt><dd>{L.texture} px</dd></div>
        <div><dt>Texture detail</dt><dd>{Math.round(L.density)} px per metre</dd></div>
        <div><dt>File</dt><dd>{L.mb.toFixed(1)} MB</dd></div>
      </dl>
      <p className="hint">{['Close up.', 'Middle distance.', 'Far away.'][i] ?? ''} Each level has its own texture, baked from the full model.</p>
    </section>
    <section>
      <h2>Size and collision</h2>
      <dl className="facts">
        <div><dt>Width × height × length</dt><dd>{g.size.map(metres).join(' × ')}</dd></div>
        <div><dt>Collision</dt><dd>{g.hulls} hulls, fill {Math.round(g.fill * 100)}%</dd></div>
      </dl>
      <label className="switch"><input type="checkbox" checked={hulls} onChange={e => set({ hulls: e.target.checked })} /><span>Show collision</span></label>
      <p className="hint">Height: {g.heightSource === 'given' ? 'the real one' : g.heightSource}. Pivot at the bottom centre, Y up, front facing +Z.</p>
    </section>
    <section>
      <button type="button" className="row between checks-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        <h2>Engine checks</h2><span className={passed === g.checks.length ? 'good' : 'warn'}>{passed} of {g.checks.length} pass</span></button>
      {open && <ul className="checks">{g.checks.map(c => <li key={c.name} className={c.ok ? '' : 'bad'}>
        {c.ok ? <Check size={14} /> : <X size={14} />}<div><b>{c.name}</b><span>{c.detail}</span></div></li>)}</ul>}
    </section>
    <div className="save">
      <button type="button" className="primary" onClick={() => get(L.mesh, file(`LOD${i}`))}><Download size={17} /><span>Download LOD{i}</span></button>
      <button type="button" className="text-btn" onClick={() => get(g.collision, file('collision'))}>Download collision hulls</button>
    </div>
  </>
}

const LIGHTS: [Light, string][] = [['studio', 'Studio'], ['daylight', 'Daylight'], ['side', 'Side light'], ['even', 'Even']]
const focusPrompt = () => document.querySelector<HTMLElement>('.composer textarea')?.focus()

function Queue({ runs }: { runs: Run[] }) {
  const set = useStore(s => s.set)
  const move = (i: number, d: number) => {
    const ids = runs.map(r => r.id)
    ;[ids[i], ids[i + d]] = [ids[i + d], ids[i]]
    api.reorder(ids)
  }
  const line = (r: Run) => r.status === 'running' ? `${r.detail}, ${minutes(r.left)} left` : r.status === 'waiting' ? 'Needs your pick' : 'Waiting its turn'
  return <Popover align="right" label="Queue" button={<span>{runs.length ? `Queue, ${runs.length}` : 'Queue'}</span>}>
    {close => <div className="stack queue">
      <h3>Queue</h3>
      {!runs.length && <p className="hint">Nothing is running. New models line up here and keep going when you close this window.</p>}
      <ul>{runs.map((r, i) => <li key={r.id}>
        <button type="button" className="q-main" onClick={() => { set({ focus: { kind: 'run', id: r.id }, compare: null }); close() }}><b>{r.name}</b><span>{line(r)}</span></button>
        {r.status === 'queued' && <>
          <button type="button" className="icon-btn" aria-label={`Move ${r.name} up`} disabled={i === 0 || runs[i - 1].status !== 'queued'} onClick={() => move(i, -1)}><ArrowUp size={15} /></button>
          <button type="button" className="icon-btn" aria-label={`Move ${r.name} down`} disabled={i === runs.length - 1} onClick={() => move(i, 1)}><ArrowDown size={15} /></button>
        </>}
        <button type="button" className="icon-btn" aria-label={`Cancel ${r.name}`} onClick={() => api.cancel(r.id)}><X size={15} /></button>
      </li>)}</ul>
    </div>}
  </Popover>
}

function Status({ runs }: { runs: Run[] }) {
  const [, redraw] = useState(0)
  const gpu = useStore(s => s.gpu)
  return <div className="status">
    <Popover align="right" label="GPU and mockup settings" button={<span className={gpu.holder ? 'gpu busy' : 'gpu'}>{gpu.freeGb.toFixed(1)} GB free</span>}>
      {() => <div className="stack">
        <h3>GPU PC</h3>
        <div className="meter"><i style={{ transform: `scaleX(${1 - gpu.freeGb / gpu.totalGb})` }} /></div>
        <p className="hint">{gpu.freeGb.toFixed(1)} of {gpu.totalGb} GB video memory free.{gpu.holder && ` ${gpu.holder} is holding the rest.`}</p>
        {live ? <p className="hint">Connected to the job server on the GPU PC. Jobs run one at a time.</p> : <>
        <h3>Mockup</h3>
        <p className="hint">Nothing is connected yet, and these memory figures are examples. Runs replay your four recorded models faster than real time, so any new prompt ends as one of those.</p>
        <label className="field"><span>Replay speed</span><select value={demo.speed} onChange={e => { demo.speed = +e.target.value; redraw(x => x + 1) }}><option value={4}>4×</option><option value={12}>12×</option><option value={40}>40×</option></select></label>
        <label className="field"><span>Pretend llama.cpp is running</span><input type="checkbox" checked={demo.memoryTaken} onChange={e => { demo.memoryTaken = e.target.checked; useStore.setState({ gpu: api.gpu() }) }} /></label>
        </>}
      </div>}
    </Popover>
    <Queue runs={runs} />
  </div>
}

function Header({ model, runs }: { model?: Model; runs: Run[] }) {
  const { surface, light, spin, compare, set, models } = useStore()
  const toggleCompare = () => set({ compare: compare || !model ? null : model.id })
  return <header>
    <span className="mark">Maquette</span>
    {model && models.length > 0 && <div className="tools">
      <Segmented<Surface> label="Surface" value={surface} onChange={v => set({ surface: v })} options={[['colour', 'Colour'], ['clay', 'Clay'], ['wire', 'Wireframe']]} />
      <Popover label="Lighting" button={<><i className={`swatch ${light}`} /><span>{LIGHTS.find(l => l[0] === light)![1]}</span></>}>
        {close => <div className="menu">{LIGHTS.map(([v, t]) => <button key={v} type="button" aria-pressed={v === light} onClick={() => { set({ light: v }); close() }}><i className={`swatch ${v}`} />{t}</button>)}</div>}
      </Popover>
      <button type="button" className="quiet-btn" aria-pressed={spin} onClick={() => set({ spin: !spin })}><Rotate3d size={17} /><span>Turn</span></button>
      <button type="button" className="quiet-btn" aria-pressed={!!compare} onClick={toggleCompare}><Columns2 size={17} /><span>Compare</span></button>
    </div>}
    <Status runs={runs} />
  </header>
}

function Library() {
  const { models, runs, focus, set } = useStore()
  const newest = models.filter((m, i) => models.findIndex(x => x.family === m.family) === i)
  const current = models.find(m => m.id === focus?.id)
  const done = (r: Run) => 1 - r.left / Math.max(1, r.stages.reduce((t, s) => t + (r.seconds[s] ?? 0), 0))
  return <nav className="library" aria-label="Your models">
    <button type="button" className="new" aria-label="New model" title="New model" onClick={() => { set({ focus: null, compare: null }); focusPrompt() }}><Plus size={20} /></button>
    {runs.map(r => {
      const c = r.candidates[r.chosen ?? Math.max(0, r.candidates.findIndex(x => x?.suggested))]
      return <button key={r.id} type="button" className={`thumb running ${r.status}`} aria-current={focus?.id === r.id} title={r.name}
        aria-label={`${r.name}, ${r.status === 'waiting' ? 'needs your pick' : r.detail}`} onClick={() => set({ focus: { kind: 'run', id: r.id }, compare: null })}>
        {c && <img src={c.cut ?? c.img} alt="" />}<i><b style={{ transform: `scaleX(${done(r)})` }} /></i>
      </button>
    })}
    {newest.map(m => <button key={m.id} type="button" className="thumb" aria-current={current?.family === m.family} aria-label={m.name} title={m.name}
      onClick={() => set({ focus: { kind: 'model', id: m.id }, compare: null })}><img src={m.thumb} alt="" /></button>)}
  </nav>
}

function Inspector({ model, geometry }: { model: Model; geometry: RefObject<BufferGeometry | null> }) {
  const { polygons, fixedPolygons, set, redo, edit, models, say } = useStore()
  const n = polygons[model.id] ?? model.polygons
  const setN = (v: number) => set({ polygons: { ...polygons, [model.id]: Math.min(v, model.max ?? v) } })
  const presets = [...PRESETS.filter(p => p.n < (model.max ?? 150_000)), { name: 'Full detail', n: model.max ?? 150_000 }]
  const versions = models.filter(m => m.family === model.family).sort((a, b) => b.version - a.version)
  const [more, setMore] = useState(false)
  const front = model.views.find(v => v.az === 0)
  const picture = model.candidates[model.chosen] ?? model.candidates[0]
  useEffect(() => setMore(false), [model.id])
  const save = async () => {
    if (!geometry.current) return
    try {
      await saveFile(`${model.name.toLowerCase().replace(/\W+/g, '-')}-${n}.glb`, await toGlb(geometry.current, model.name))
      say('GLB saved')
    } catch { say('The file was not saved. Try again.') }
  }
  return <aside className="inspector" aria-label="Model details">
    <div className="title"><h1>{model.name}</h1>
      <p className={more ? 'open' : ''}>{model.prompt || 'Made from your picture'}</p>
      {model.prompt.length > 100 && <button type="button" className="text-btn" onClick={() => setMore(!more)}>{more ? 'Show less' : 'Show all'}</button>}
    </div>
    {!model.game && <section>
      <div className="row between"><h2>Polygons</h2><PolygonField value={n} onChange={setN} /></div>
      <PolygonSlider value={n} onChange={setN} max={model.max} />
      <div className="ticks">{presets.map(p => <button key={p.name} type="button" aria-pressed={p.n === n} onClick={() => setN(p.n)}>{p.name}</button>)}</div>
      {fixedPolygons ? <p className="hint">This browser blocks the polygon tool, so you are seeing full detail.</p> : n < 8_000 && !model.textured && <p className="hint">Colour gets softer this low, because this model has no texture yet.</p>}
    </section>}
    {model.game && <GameReady model={model} />}
    <section>
      <h2>How it was made</h2>
      {model.photos ? <>
        <ul className="photos">{model.candidates.map(c => <li key={c.img}><img src={c.cut ?? c.img} alt="" /></li>)}</ul>
        <p className="hint">Built from your {model.candidates.length} photos. Its outline matches them {Math.round(model.match * 100)}%.</p>
      </> : <><ol className="recipe">
        <li><img src={picture.cut ?? picture.img} alt="" /><div><b>Picture</b><span>{model.source ? 'Your own' : `${model.chosen + 1} of ${model.candidates.length}`}</span></div>
          {!model.source && <button type="button" className="quiet-btn" onClick={() => redo(model, 'pick')}>Change</button>}</li>
        <li>{front && <img src={front.img} alt="" />}<div><b>Six views</b><span>{model.attempts === 1 ? 'First try' : `${model.attempts} tries`}</span></div>
          <button type="button" className="quiet-btn" onClick={() => redo(model, 'views')}>Redo</button></li>
        <li><img src={model.thumb} alt="" className="grey" /><div><b>Shape</b><span>{Math.round(model.match * 100)}% outline match</span></div>
          <button type="button" className="quiet-btn" onClick={() => redo(model, 'shape')}>Redo</button></li>
      </ol>
      <button type="button" className="text-btn" onClick={() => edit({ branch: model.id, prompt: model.prompt })}>Change the words, make a new version</button></>}
    </section>
    {versions.length > 1 && <section><h2>Versions</h2><ul className="versions">{versions.map(v => <li key={v.id}>
      <button type="button" aria-current={v.id === model.id} onClick={() => set({ focus: { kind: 'model', id: v.id } })}><b>{v.version}</b><span>{v.note}</span></button></li>)}</ul></section>}
    {!model.game && <div className="save"><button type="button" className="primary" onClick={save}><Download size={17} /><span>Download GLB</span></button></div>}
  </aside>
}

function ComparePane({ id, left }: { id: string; left: number }) {
  const { models, set } = useStore()
  const model = models.find(m => m.id === id)!
  const [want, setN] = useState(left > 10_000 ? 3_000 : 150_000)
  const n = Math.min(want, model.max ?? want)
  return <div className="pane">
    <Viewer id="b" url={model.mesh} triangles={n} />
    <div className="pane-foot">
      <select aria-label="Model on the right" value={id} onChange={e => set({ compare: e.target.value })}>{models.map(m => <option key={m.id} value={m.id}>{m.name}{m.version > 1 ? `, version ${m.version}` : ''}</option>)}</select>
      <PolygonSlider value={n} onChange={setN} max={model.max} label="Polygons on the right" /><PolygonField value={n} onChange={setN} />
      <button type="button" className="icon-btn" aria-label="Stop comparing" onClick={() => set({ compare: null })}><X size={16} /></button>
    </div>
  </div>
}

const IDEAS = ['Wooden barrel with a brass tap', 'Glass flask of green poison', 'Iron-bound treasure chest', 'Desert knight in a long coat']

export function App() {
  const { ready, focus, models, runs, compare, polygons, lod, hulls, toast, fresh, edit, offline } = useStore()
  const geometry = useRef<BufferGeometry | null>(null)
  const model = focus?.kind === 'model' ? models.find(m => m.id === focus.id) : undefined
  const run = focus?.kind === 'run' ? runs.find(r => r.id === focus.id) : undefined
  if (!ready) return null
  return <div className={`app ${model ? 'has-model' : ''} ${compare ? 'comparing' : ''}`}>
    <Header model={model} runs={runs} />
    <Library />
    <main>
      {model && <div className="pane"><Viewer id="a" {...shownOf(model, lod, polygons)} collision={hulls ? model.game?.collision : undefined} reveal={fresh === model.id} onGeometry={g => { geometry.current = g }} />
        {compare && <div className="pane-foot left"><b>{model.name}</b><span>{shownOf(model, lod, polygons).triangles.toLocaleString()} triangles</span></div>}</div>}
      {model && compare && <ComparePane id={compare} left={polygons[model.id] ?? model.polygons} />}
      {run && <RunStage key={run.id} run={run} />}
      {offline && <div className="blank"><h1>Can't reach the GPU PC</h1><p>{offline}. Start the server there and the tunnel here (see docs/server.md), then reload.</p></div>}
      {!offline && !model && !run && <div className="blank"><h1>What do you want to make?</h1><p>One object works best. Add a picture if you already have one.</p>
        <ul>{IDEAS.map(t => <li key={t}><button type="button" onClick={() => { edit({ prompt: t }); focusPrompt() }}>{t}</button></li>)}</ul></div>}
    </main>
    {model && <Inspector model={model} geometry={geometry} />}
    <Composer />
    <div className="toast" role="status">{toast && <p key={toast}>{toast}</p>}</div>
  </div>
}
