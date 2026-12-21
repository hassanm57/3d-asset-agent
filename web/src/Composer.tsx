import { ArrowUp, GitBranch, ImagePlus, SlidersHorizontal, Triangle, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api } from './mock'
import { DEFAULTS, useStore } from './store'
import { PolygonField, PolygonSlider, Popover, PRESETS } from './ui'

export function Composer() {
  const { draft, edit, submit, models, say } = useStore()
  const text = useRef<HTMLTextAreaElement>(null), file = useRef<HTMLInputElement>(null)
  const [drag, setDrag] = useState(false)
  const [, recheck] = useState(0)
  const branch = models.find(m => m.id === draft.branch)
  const gpu = api.gpu()
  const s = draft.settings
  const setting = (p: Partial<typeof s>) => edit({ settings: { ...s, ...p } })
  const preset = PRESETS.find(p => p.n === draft.polygons)

  const attach = (f?: File | null) => {
    if (!f) return
    if (!f.type.startsWith('image/')) return say('That file is not a picture. Use PNG, JPG or WebP.')
    const r = new FileReader()
    r.onload = () => { edit({ image: String(r.result) }); text.current?.focus() }
    r.readAsDataURL(f)
  }
  useEffect(() => {
    const el = text.current!
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 132)}px`
  }, [draft.prompt])
  useEffect(() => { if (draft.branch) text.current?.focus() }, [draft.branch])
  useEffect(() => {
    let depth = 0
    const has = (e: DragEvent) => !!e.dataTransfer?.types.includes('Files')
    const enter = (e: DragEvent) => { if (has(e)) { depth++; setDrag(true) } }
    const leave = (e: DragEvent) => { if (has(e) && --depth <= 0) { depth = 0; setDrag(false) } }
    const over = (e: DragEvent) => { if (has(e)) e.preventDefault() }
    const drop = (e: DragEvent) => { if (has(e)) { e.preventDefault(); depth = 0; setDrag(false); attach(e.dataTransfer!.files[0]) } }
    addEventListener('dragenter', enter)
    addEventListener('dragleave', leave)
    addEventListener('dragover', over)
    addEventListener('drop', drop)
    return () => {
      removeEventListener('dragenter', enter)
      removeEventListener('dragleave', leave)
      removeEventListener('dragover', over)
      removeEventListener('drop', drop)
    }
  }, [])

  return <>
    {drag && <div className="dropzone"><p>Drop the picture to turn it into 3D</p></div>}
    <form className="composer" onSubmit={e => { e.preventDefault(); submit() }}>
      {gpu.holder && <div className="notice" role="status">
        <p><strong>{gpu.holder} is using {(gpu.totalGb - gpu.freeGb).toFixed(1)} GB of video memory.</strong> Drawing six views needs about 14 GB. Close it on the GPU PC, or this run will take much longer.</p>
        <button type="button" className="quiet-btn" onClick={() => recheck(x => x + 1)}>Check again</button>
      </div>}
      {(draft.image || branch) && <div className="chips">
        {draft.image && <span className="chip pic"><img src={draft.image} alt="" /><span>This exact picture becomes the model. Front-on pictures work best.</span>
          <button type="button" aria-label="Remove picture" onClick={() => edit({ image: undefined })}><X size={14} /></button></span>}
        {branch && <span className="chip"><GitBranch size={14} /><span>New version of {branch.name}</span>
          <button type="button" aria-label="Stop making a version" onClick={() => edit({ branch: undefined, prompt: '' })}><X size={14} /></button></span>}
      </div>}
      <textarea ref={text} rows={1} value={draft.prompt} aria-label="Describe the object" onChange={e => edit({ prompt: e.target.value })}
        placeholder={draft.image ? 'Describe it in a few words (optional, helps the hidden sides)' : 'Describe one object'}
        onPaste={e => { const f = e.clipboardData.files[0]; if (f) { e.preventDefault(); attach(f) } }}
        onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); submit() } }} />
      <div className="composer-row">
        <input ref={file} type="file" accept="image/*" hidden onChange={e => { attach(e.target.files?.[0]); e.target.value = '' }} />
        <button type="button" className="quiet-btn" onClick={() => file.current!.click()}><ImagePlus size={17} /><span>Picture</span></button>
        <Popover up label="Polygons" button={<><Triangle size={15} /><span>{preset?.name ?? draft.polygons.toLocaleString()}</span></>}>
          {() => <div className="stack">
            <div className="row between"><h3>Polygons</h3><PolygonField value={draft.polygons} onChange={polygons => edit({ polygons })} /></div>
            <PolygonSlider value={draft.polygons} onChange={polygons => edit({ polygons })} />
            <div className="presets">{PRESETS.map(p => <button key={p.name} type="button" aria-pressed={p.n === draft.polygons} onClick={() => edit({ polygons: p.n })}><b>{p.name}</b><span>{p.n.toLocaleString()}</span></button>)}</div>
            <p className="hint">You can change this after the model is made, too.</p>
          </div>}
        </Popover>
        <Popover up label="Advanced settings" button={<><SlidersHorizontal size={16} /><span>Advanced</span></>}>
          {() => <div className="stack">
            <h3>Advanced</h3>
            <label className="field"><span>Pictures to paint</span><input type="number" min={2} max={8} value={s.pictures} onChange={e => setting({ pictures: +e.target.value })} /></label>
            <label className="field"><span>Seed</span><input type="text" inputMode="numeric" placeholder="Random" value={s.seed ?? ''} onChange={e => { const v = e.target.value.replace(/\D/g, ''); setting({ seed: v ? +v : null }) }} /></label>
            <label className="field"><span>Steps for the views</span><input type="number" min={20} max={75} step={5} value={s.viewSteps} onChange={e => setting({ viewSteps: +e.target.value })} /></label>
            <label className="field wide"><span>Leave out</span><input type="text" placeholder="base, stand" value={s.avoid} onChange={e => setting({ avoid: e.target.value })} /></label>
            <button type="button" className="text-btn" onClick={() => edit({ settings: DEFAULTS })}>Reset to defaults</button>
          </div>}
        </Popover>
        <button type="submit" className="primary create" disabled={!draft.prompt.trim() && !draft.image}><span>Create</span><ArrowUp size={17} strokeWidth={2.4} /></button>
      </div>
    </form>
  </>
}
