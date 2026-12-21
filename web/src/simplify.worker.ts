import { MeshoptSimplifier } from 'meshoptimizer/simplifier'

export interface Job { job: number; id: number; triangles: number; mesh?: { position: Float32Array; colour: Float32Array; index: Uint32Array } }
export interface Result { job: number; index?: Uint32Array; normal?: Float32Array; error?: string }

const meshes = new Map<number, NonNullable<Job['mesh']>>()

function normals(p: Float32Array, index: Uint32Array) {
  const n = new Float32Array(p.length)
  for (let i = 0; i < index.length; i += 3) {
    const a = index[i] * 3, b = index[i + 1] * 3, c = index[i + 2] * 3
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2]
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2]
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx
    for (const k of [a, b, c]) { n[k] += x; n[k + 1] += y; n[k + 2] += z }
  }
  for (let i = 0; i < n.length; i += 3) {
    const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1
    n[i] /= l; n[i + 1] /= l; n[i + 2] /= l
  }
  return n
}

/** Weighs shape and painted colour. Vertices are reused, so colour stays exact where a vertex survives. */
async function reduce({ position, colour, index }: NonNullable<Job['mesh']>, triangles: number) {
  if (triangles * 3 >= index.length) return index.slice()
  await MeshoptSimplifier.ready
  const target = Math.max(12, Math.floor(triangles) * 3)
  let [out] = MeshoptSimplifier.simplifyWithAttributes(index, position, 3, colour, 3, [0.25, 0.25, 0.25], null, target, 1)
  // tightly tangled meshes can refuse to go lower while keeping their topology; the loose method always gets there
  if (out.length > target * 1.15) [out] = MeshoptSimplifier.simplifySloppy(index, position, 3, null, target, 1)
  return out.slice()
}

const reply = (r: Result, move: Transferable[] = []) => (self as unknown as Worker).postMessage(r, move)
self.onmessage = async (e: MessageEvent<Job>) => {
  const { job, id, triangles, mesh } = e.data
  if (mesh) meshes.set(id, mesh)
  try {
    const m = meshes.get(id)!
    const index = await reduce(m, triangles)
    const normal = normals(m.position, index)
    reply({ job, index, normal }, [index.buffer, normal.buffer])
  } catch (err) { reply({ job, error: String(err) }) }
}
