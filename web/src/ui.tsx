import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'

export const PRESETS = [
  { name: 'Mobile', n: 3_000 }, { name: 'Game prop', n: 20_000 }, { name: 'Hero', n: 60_000 }, { name: 'Full detail', n: 150_000 },
]
const LO = 500, HI = 150_000
export const clampPolys = (n: number) => Math.round(Math.min(HI, Math.max(LO, n || LO)))
const toSlider = (n: number, hi = HI) => (Math.log(Math.min(n, hi) / LO) / Math.log(hi / LO)) * 1000
const fromSlider = (v: number, hi = HI) => {
  if (v >= 1000) return hi
  const n = LO * (hi / LO) ** (v / 1000)
  const step = n < 5_000 ? 100 : n < 30_000 ? 500 : 1_000
  return Math.min(hi, clampPolys(Math.round(n / step) * step))
}

export const minutes = (s: number) => {
  if (s < 50) return 'less than a minute'
  const m = Math.round(s / 60)
  return m === 1 ? 'about a minute' : `about ${m} minutes`
}

export function Segmented<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return <div className="segmented" role="radiogroup" aria-label={label}>
    {options.map(([v, text]) => <button key={v} type="button" role="radio" aria-checked={v === value} onClick={() => onChange(v)}>{text}</button>)}
  </div>
}

export function PolygonSlider({ value, onChange, label = 'Polygons', max }: { value: number; onChange: (n: number) => void; label?: string; max?: number }) {
  return <input className="slider" type="range" min={0} max={1000} step={1} aria-label={label} aria-valuetext={`${value.toLocaleString()} triangles`}
    value={toSlider(value, max)} style={{ '--p': `${toSlider(value, max) / 10}%` } as CSSProperties} onChange={e => onChange(fromSlider(+e.target.value, max))} />
}

export function PolygonField({ value, onChange }: { value: number; onChange: (n: number) => void }) {
  const [text, setText] = useState<string | null>(null)
  const commit = () => { if (text !== null) onChange(clampPolys(+text.replace(/\D/g, ''))); setText(null) }
  return <input className="number" inputMode="numeric" aria-label="Exact number of triangles" value={text ?? value.toLocaleString()}
    onFocus={e => { setText(String(value)); const el = e.currentTarget; requestAnimationFrame(() => el.select()) }}
    onChange={e => setText(e.target.value)} onBlur={commit} onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); e.currentTarget.blur() } }} />
}

interface PopoverProps { button: ReactNode; label: string; children: (close: () => void) => ReactNode; align?: 'left' | 'right'; up?: boolean }

export function Popover({ button, label, children, align = 'left', up = false }: PopoverProps) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const out = (e: PointerEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false) }
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { setOpen(false); ref.current?.querySelector('button')?.focus() } }
    addEventListener('pointerdown', out)
    addEventListener('keydown', key)
    return () => { removeEventListener('pointerdown', out); removeEventListener('keydown', key) }
  }, [open])
  return <div className="popover" ref={ref}>
    <button type="button" className="quiet-btn" aria-expanded={open} aria-label={label} onClick={() => setOpen(!open)}>{button}</button>
    {open && <div className={`sheet ${align} ${up ? 'up' : ''}`} role="dialog" aria-label={label}>{children(() => setOpen(false))}</div>}
  </div>
}
