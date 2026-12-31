import { useEffect, useState } from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import type { Job, Result } from './simplify.worker'

export interface Maps { map: THREE.Texture; normalMap: THREE.Texture | null; normalScale: THREE.Vector2; roughness: number }
export interface Source {
  position: Float32Array; colour: Float32Array; index: Uint32Array
  uv?: Float32Array; normal?: Float32Array; maps?: Maps // models with a real texture
  fit: (g: THREE.BufferGeometry) => THREE.BufferGeometry // the same placing, for things drawn with the model
}

const cache = new Map<string, Promise<Source>>()

async function parse(url: string) {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  // the demo wraps files as {"glb": base64}; the job server sends plain .glb files
  const bytes = url.endsWith('.glb') ? new Uint8Array(await res.arrayBuffer()) : Uint8Array.from(atob((await res.json()).glb), c => c.charCodeAt(0))
  return { gltf: await new GLTFLoader().parseAsync(bytes.buffer, ''), bytes }
}

/** The original file, for downloads that must stay exactly as made (real size, textures, names). */
export const original = async (url: string) => new Blob([(await parse(url)).bytes], { type: 'model/gltf-binary' })

/** Collision hulls: every mesh in the file, in file units. */
export async function hulls(url: string) {
  const { gltf } = await parse(url)
  const out: THREE.BufferGeometry[] = []
  gltf.scene.updateMatrixWorld(true)
  gltf.scene.traverse(o => { if ((o as THREE.Mesh).isMesh) out.push((o as THREE.Mesh).geometry.clone().applyMatrix4(o.matrixWorld)) })
  return out
}
const linear = (v: number) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)

async function load(url: string): Promise<Source> {
  const { gltf } = await parse(url)
  let mesh: THREE.Mesh | undefined
  gltf.scene.traverse(o => { if ((o as THREE.Mesh).isMesh) mesh = o as THREE.Mesh })
  const g = mesh!.geometry
  // Stand every model on the floor, centred, 2 units along its longest side.
  g.computeBoundingBox()
  const box = g.boundingBox!, size = box.getSize(new THREE.Vector3()), mid = box.getCenter(new THREE.Vector3())
  const k = 2 / Math.max(size.x, size.y, size.z)
  const fit = (x: THREE.BufferGeometry) => x.translate(-mid.x, -box.min.y, -mid.z).scale(k, k, k)
  fit(g)
  const p = g.getAttribute('position'), c = g.getAttribute('color')
  const position = new Float32Array(p.count * 3), colour = new Float32Array(p.count * 3)
  for (let i = 0; i < p.count; i++) {
    position.set([p.getX(i), p.getY(i), p.getZ(i)], i * 3)
    // our pipeline writes sRGB bytes; lighting needs linear values. Textured models have no point colours
    colour.set(c ? [linear(c.getX(i)), linear(c.getY(i)), linear(c.getZ(i))] : [1, 1, 1], i * 3)
  }
  const index = Uint32Array.from(g.index!.array), mat = mesh!.material as THREE.MeshStandardMaterial
  if (!mat.map) return { position, colour, index, fit }
  for (const t of [mat.map, mat.normalMap]) if (t) t.anisotropy = 8
  return {
    position, colour, index, fit, uv: Float32Array.from(g.getAttribute('uv').array), normal: Float32Array.from(g.getAttribute('normal').array),
    maps: { map: mat.map, normalMap: mat.normalMap, normalScale: mat.normalScale, roughness: mat.roughness },
  }
}

export function useSource(url: string) {
  const [state, set] = useState<{ url: string; source?: Source; error?: boolean }>({ url })
  useEffect(() => {
    let live = true
    if (!cache.has(url)) cache.set(url, load(url))
    cache.get(url)!.then(source => live && set({ url, source }), () => { cache.delete(url); if (live) set({ url, error: true }) })
    return () => { live = false }
  }, [url])
  return state.url === url ? state : { url }
}

const worker = new Worker(new URL('./simplify.worker.ts', import.meta.url), { type: 'module' })
const waiting = new Map<number, (r: Result) => void>()
const sent = new Map<Source, number>()
let jobs = 0
worker.onmessage = (e: MessageEvent<Result>) => { waiting.get(e.data.job)?.(e.data); waiting.delete(e.data.job) }
worker.onerror = () => { waiting.forEach((done, job) => done({ job, error: 'worker' })); waiting.clear() }

/** Reduce to about `triangles` in the background. If the browser blocks it, the full model comes back with `full` set. */
export async function simplify(s: Source, triangles: number): Promise<{ g: THREE.BufferGeometry; full: boolean }> {
  const job = ++jobs, known = sent.get(s), id = known ?? sent.size
  if (known === undefined) sent.set(s, id)
  const r = await new Promise<Result>(done => {
    waiting.set(job, done)
    worker.postMessage({ job, id, triangles, mesh: known === undefined ? { position: s.position, colour: s.colour, index: s.index, uv: s.uv, normal: s.normal } : undefined } satisfies Job)
  })
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.BufferAttribute(s.position, 3))
  g.setAttribute('color', new THREE.BufferAttribute(s.colour, 3))
  g.setIndex(new THREE.BufferAttribute(r.index ?? s.index, 1))
  if (s.uv) g.setAttribute('uv', new THREE.BufferAttribute(s.uv, 2))
  if (s.maps) g.userData.maps = s.maps
  if (s.normal) g.setAttribute('normal', new THREE.BufferAttribute(s.normal, 3)) // shared across texture cuts, so they stay invisible
  else if (r.normal) g.setAttribute('normal', new THREE.BufferAttribute(r.normal, 3))
  else g.computeVertexNormals()
  return { g, full: !r.index }
}

export async function toGlb(g: THREE.BufferGeometry, name: string): Promise<Blob> {
  const { GLTFExporter } = await import('three/examples/jsm/exporters/GLTFExporter.js')
  // drop vertices the simplifier no longer uses
  const { mergeVertices } = await import('three/examples/jsm/utils/BufferGeometryUtils.js')
  const maps = g.userData.maps as Maps | undefined
  const material = new THREE.MeshStandardMaterial(maps ? { ...maps } : { vertexColors: true, roughness: 0.7 })
  if (maps) { g = g.clone(); g.deleteAttribute('color'); g.userData = {} }
  const mesh = new THREE.Mesh(mergeVertices(g.toNonIndexed()), material)
  mesh.name = name
  return new Blob([await new GLTFExporter().parseAsync(mesh, { binary: true }) as ArrayBuffer], { type: 'model/gltf-binary' })
}

interface Host { use(name: 'downloads'): Promise<{ save(f: { filename: string; data: Blob }): Promise<unknown> } | null> }

/** Shared as a claude.ai artifact, the page must ask its host to save; anywhere else a plain download link works. */
export async function saveFile(filename: string, data: Blob) {
  const host = (window as { claude?: Host }).claude
  if (host) {
    const downloads = await host.use('downloads')
    if (!downloads) throw new Error('downloads unavailable')
    await downloads.save({ filename, data })
    return
  }
  const url = URL.createObjectURL(data)
  Object.assign(document.createElement('a'), { href: url, download: filename }).click()
  setTimeout(() => URL.revokeObjectURL(url), 5000)
}
