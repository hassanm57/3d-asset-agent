import { Check } from 'lucide-react'
import { useEffect, useState, type CSSProperties } from 'react'
import { api } from './api'
import type { Run, StageId } from './types'
import { minutes } from './ui'
import { Viewer } from './Viewer'

const NAMES: Record<StageId, string> = { paint: 'Paint', cut: 'Cut out', pick: 'Your pick', views: 'Six views', shape: 'Shape', colour: 'Colour', game: 'Game-ready' }

/** The quality checks' wording, in plain words. */
const plain = (r = '') => {
  const n = r.match(/(\d+) separate/)
  return n ? `${n[1]} objects` : /border|crop/.test(r) ? 'Cut off at the edge' : r
}

/** Each segment is as long as that stage takes, so the bar moves at an honest, even pace. */
function Track({ run }: { run: Run }) {
  const at = run.stages.indexOf(run.stage)
  return <div className="track">
    <ol>
      {run.stages.map((s, i) => {
        const state = i < at ? 'done' : i === at ? 'now' : 'todo'
        const p = i < at ? 1 : i > at ? 0 : run.progress
        return <li key={s} className={`${state} ${s === 'pick' ? 'pick' : ''}`} style={s === 'pick' ? undefined : { flexGrow: Math.max(16, run.seconds[s] ?? 0) }} aria-current={i === at ? 'step' : undefined}>
          <i><b style={{ transform: `scaleX(${p})` }} /></i><span>{NAMES[s]}</span>
        </li>
      })}
    </ol>
    <p><strong>{run.detail}</strong>
      {run.status === 'running' && <span>{minutes(run.left)} left<button type="button" className="text-btn" onClick={() => api.cancel(run.id)}>Cancel</button></span>}
      {run.status === 'waiting' && <span>then {minutes(run.left)}<button type="button" className="text-btn" onClick={() => api.cancel(run.id)}>Cancel</button></span>}</p>
  </div>
}

function Candidates({ run }: { run: Run }) {
  const waiting = run.status === 'waiting'
  const suggested = run.candidates.findIndex(c => c?.suggested)
  const [sel, setSel] = useState<number | null>(null)
  const chosen = sel ?? Math.max(0, suggested)
  const count = Math.max(run.candidates.length, run.stage === 'paint' ? run.total ?? 6 : 0)
  useEffect(() => {
    if (!waiting) return
    const key = (e: KeyboardEvent) => {
      const on = e.target as HTMLElement
      if (on.closest('textarea,input,select')) return
      const k = +e.key
      if (k >= 1 && k <= run.candidates.length) setSel(k - 1)
      if (e.key === 'Enter' && !on.closest('button')) api.pick(run.id, chosen)
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [waiting, run.id, run.candidates.length, chosen])
  return <div className="candidates" data-count={count}>
    <div className="cand-grid" role={waiting ? 'radiogroup' : undefined} aria-label={waiting ? 'Pictures' : undefined}>
      {Array.from({ length: count }, (_, i) => {
        const c = run.candidates[i]
        if (!c) {
          const now = run.stage === 'paint' && i === run.candidates.length
          return <div key={i} className="tile empty"><i style={{ transform: `scaleY(${now ? (run.progress * count) % 1 : 0})` }} /></div>
        }
        return <button key={i} type="button" className={`tile ${c.cut ? 'cut' : ''}`} disabled={!waiting} role={waiting ? 'radio' : undefined}
          aria-checked={waiting ? chosen === i : undefined} aria-label={`Picture ${i + 1}${c.suggested ? ', suggested' : ''}${c.ok === false ? `, ${plain(c.reason)}` : ''}`}
          onClick={() => setSel(i)} onDoubleClick={() => api.pick(run.id, i)}>
          <img src={c.img} alt="" className="full" />
          {c.cut && <img src={c.cut} alt="" className="cutout" />}
          {waiting && c.suggested && <span className="tag">Suggested</span>}
          {waiting && c.ok === false && <span className="tag warn">{plain(c.reason)}</span>}
          {waiting && chosen === i && <span className="tick"><Check size={15} strokeWidth={2.6} /></span>}
        </button>
      })}
    </div>
    {waiting && <button type="button" className="primary decide" onClick={() => api.pick(run.id, chosen)}>Make this one 3D</button>}
  </div>
}

const VIEW_NAMES: Record<number, string> = { 0: 'Front', 45: '45°', 90: 'Left', 180: 'Back', 270: 'Right', 315: '315°' }

/** Views stand where their cameras stand: front nearest to you, back furthest away. */
function Turntable({ run }: { run: Run }) {
  const picture = run.chosen !== null ? run.candidates[run.chosen] : undefined
  return <div className="turntable">
    <div className="ring" />
    {[180, 90, 270, 45, 315, 0].map(az => {
      const v = run.views.find(x => x.az === az), t = (az * Math.PI) / 180
      const depth = (1 + Math.cos(t)) / 2
      return <figure key={az} className={v ? 'in' : ''} style={{ left: `${50 - Math.sin(t) * 38}%`, top: `${47 + Math.cos(t) * 25}%`, '--s': 0.66 + depth * 0.4, zIndex: Math.round(depth * 10) } as CSSProperties}>
        {v ? <img src={v.img} alt={`${VIEW_NAMES[az]} view`} /> : <span />}
        <figcaption>{VIEW_NAMES[az]}</figcaption>
      </figure>
    })}
    {picture && !run.views.length && <img className="centre" src={picture.cut ?? picture.img} alt="Chosen picture" />}
  </div>
}

export function RunStage({ run }: { run: Run }) {
  const picking = run.stage === 'paint' || run.stage === 'cut' || run.stage === 'pick'
  return <section className="run" aria-label={`Making ${run.name}`}>
    <div className="run-body">
      {run.mesh ? <Viewer id="a" url={run.mesh} triangles={run.request.polygons} surface="clay" />
        : picking ? <Candidates run={run} /> : <Turntable run={run} />}
    </div>
    <Track run={run} />
  </section>
}
