import { useEffect, useState } from 'react'
import { MeshoptSimplifier } from 'meshoptimizer'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'

export interface Source { position: Float32Array; colour: Float32Array; index: Uint32Array }

const cache = new Map<string, Promise<Source>>()
const linear = (v: number) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)

async function load(url: string): Promise<Source> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  const bytes = Uint8Array.from(atob((await res.json()).glb), c => c.charCodeAt(0))
  const gltf = await new GLTFLoader().parseAsync(bytes.buffer, '')
  let mesh: THREE.Mesh | undefined
  gltf.scene.traverse(o => { if ((o as THREE.Mesh).isMesh) mesh = o as THREE.Mesh })
  const g = mesh!.geometry
  // Stand every model on the floor, centred, 2 units along its longest side.
  g.computeBoundingBox()
  const box = g.boundingBox!, size = box.getSize(new THREE.Vector3()), mid = box.getCenter(new THREE.Vector3())
  const k = 2 / Math.max(size.x, size.y, size.z)
  g.translate(-mid.x, -box.min.y, -mid.z).scale(k, k, k)
  const p = g.getAttribute('position'), c = g.getAttribute('color')
  const position = new Float32Array(p.count * 3), colour = new Float32Array(p.count * 3)
  for (let i = 0; i < p.count; i++) {
    position.set([p.getX(i), p.getY(i), p.getZ(i)], i * 3)
    // our pipeline writes sRGB bytes; lighting needs linear values
    colour.set([linear(c.getX(i)), linear(c.getY(i)), linear(c.getZ(i))], i * 3)
  }
  return { position, colour, index: Uint32Array.from(g.index!.array) }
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

/** Reduce to about `triangles`, weighing shape and painted colour. Vertices are reused, so colour stays exact where it survives. */
export async function simplify(s: Source, triangles: number): Promise<THREE.BufferGeometry> {
  let index = s.index
  if (triangles * 3 < index.length) {
    await MeshoptSimplifier.ready
    const target = Math.max(12, Math.floor(triangles) * 3)
    ;[index] = MeshoptSimplifier.simplifyWithAttributes(s.index, s.position, 3, s.colour, 3, [0.25, 0.25, 0.25], null, target, 1)
    // tightly tangled meshes can refuse to go lower while keeping their topology; the loose method always gets there
    if (index.length > target * 1.15) [index] = MeshoptSimplifier.simplifySloppy(s.index, s.position, 3, null, target, 1)
  }
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.BufferAttribute(s.position, 3))
  g.setAttribute('color', new THREE.BufferAttribute(s.colour, 3))
  g.setIndex(new THREE.BufferAttribute(index, 1))
  g.computeVertexNormals()
  return g
}

export async function toGlb(g: THREE.BufferGeometry, name: string): Promise<Blob> {
  const { GLTFExporter } = await import('three/examples/jsm/exporters/GLTFExporter.js')
  // drop vertices the simplifier no longer uses
  const { mergeVertices } = await import('three/examples/jsm/utils/BufferGeometryUtils.js')
  const mesh = new THREE.Mesh(mergeVertices(g.toNonIndexed()), new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7 }))
  mesh.name = name
  return new Blob([await new GLTFExporter().parseAsync(mesh, { binary: true }) as ArrayBuffer], { type: 'model/gltf-binary' })
}
