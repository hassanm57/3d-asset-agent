import { OrbitControls } from '@react-three/drei'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import type { OrbitControls as Controls } from 'three-stdlib'
import { hulls, simplify, useSource, type Maps, type Source } from './mesh'
import { useStore, type Light, type Surface } from './store'

const LIGHTS: Record<Light, { sky: number; ground: string; key: number; at: [number, number, number]; fill: number; rim: number }> = {
  studio: { sky: 1.1, ground: '#4a4a4a', key: 2.6, at: [3, 5, 4], fill: 0.9, rim: 1.2 },
  daylight: { sky: 2.2, ground: '#8a8272', key: 3.2, at: [-4, 7, 3], fill: 0.4, rim: 0.3 },
  side: { sky: 0.25, ground: '#1c1c1c', key: 4.4, at: [-6, 2.4, 0.6], fill: 0.1, rim: 1.8 },
  even: { sky: 3.6, ground: '#ffffff', key: 0, at: [0, 5, 5], fill: 0, rim: 0 },
}

/** Both compare panes read and write this one camera. */
const shared = { position: new THREE.Vector3(1.9, 1.75, 4.6), target: new THREE.Vector3(0, 0.95, 0), owner: '' }

/** Aim at the middle of a newly opened model, at a distance that fits it, keeping the current viewing direction. */
function frame(source: Source, aspect: number) {
  let h = 0, r = 0
  for (let i = 0; i < source.position.length; i += 3) {
    h = Math.max(h, source.position[i + 1])
    r = Math.max(r, Math.hypot(source.position[i], source.position[i + 2]))
  }
  const way = shared.position.clone().sub(shared.target).normalize()
  shared.target.set(0, h / 2, 0)
  shared.position.copy(shared.target).addScaledVector(way, (Math.max(h / 2, r / Math.max(1, aspect)) / 0.287) * 1.2 + r / 2)
  shared.owner = 'frame'
}

function Rig({ id }: { id: string }) {
  const { camera, size } = useThree()
  const ref = useRef<Controls>(null)
  const spin = useStore(s => s.spin)
  // keep the whole model in frame when the pane is narrow
  useEffect(() => {
    const c = camera as THREE.PerspectiveCamera
    c.fov = size.width / size.height < 1 ? Math.min(62, 32 / (size.width / size.height)) : 32
    c.updateProjectionMatrix()
  }, [camera, size])
  useFrame(() => {
    const c = ref.current
    if (!c) return
    if (shared.owner && shared.owner !== id) {
      camera.position.copy(shared.position)
      c.target.copy(shared.target)
      camera.lookAt(c.target)
      if (shared.owner === 'frame' && id === 'a') shared.owner = 'a'
    } else {
      shared.position.copy(camera.position)
      shared.target.copy(c.target)
    }
  }) // default priority: a positive one would switch off automatic drawing
  useEffect(() => {
    camera.position.copy(shared.position)
    return () => { if (shared.owner === id) shared.owner = '' }
  }, [camera, id])
  return <OrbitControls ref={ref as never} makeDefault target={shared.target.toArray()} enableDamping dampingFactor={0.09}
    minDistance={1.6} maxDistance={11} maxPolarAngle={Math.PI * 0.94} autoRotate={spin && id === 'a'} autoRotateSpeed={1.1}
    onStart={() => { shared.owner = id }} />
}

const CLAY = new THREE.Color('#a9a7a3')

function Body({ geometry, surface, reveal }: { geometry: THREE.BufferGeometry; surface: Surface; reveal: boolean }) {
  const mix = useRef({ value: reveal || surface !== 'colour' ? 0 : 1 })
  const hold = useRef(reveal ? 0.7 : 0)
  const maps = geometry.userData.maps as Maps | undefined
  const material = useMemo(() => {
    const m = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9, metalness: 0, side: THREE.DoubleSide, ...maps })
    m.onBeforeCompile = s => {
      s.uniforms.uMix = mix.current
      s.uniforms.uClay = { value: CLAY }
      s.fragmentShader = 'uniform float uMix;\nuniform vec3 uClay;\n' + s.fragmentShader
        .replace('#include <color_fragment>', 'diffuseColor.rgb = mix(uClay, diffuseColor.rgb * vColor.rgb, uMix);')
    }
    return m
  }, [maps])
  useFrame((_, dt) => {
    if (hold.current > 0) { hold.current -= dt; return }
    mix.current.value = THREE.MathUtils.damp(mix.current.value, surface === 'colour' ? 1 : 0, reveal ? 2.4 : 9, dt)
  })
  return <>
    <mesh geometry={geometry} material={material} />
    {surface === 'wire' && <mesh geometry={geometry}><meshBasicMaterial wireframe color="#161616" transparent opacity={0.5} polygonOffset polygonOffsetFactor={-1} /></mesh>}
  </>
}

/** Soft contact shadow: darkest where the model is close to the floor. Drawn once per model from its points. */
function Shadow({ source, opacity }: { source: Source; opacity: number }) {
  const map = useMemo(() => {
    const N = 96, SPAN = 4, dark = new Float32Array(N * N), p = source.position
    for (let i = 0; i < p.length; i += 3) {
      const near = Math.max(0, 1 - p[i + 1] / 0.7) ** 2
      const x = Math.floor((p[i] / SPAN + 0.5) * N), z = Math.floor((p[i + 2] / SPAN + 0.5) * N)
      if (near > 0 && x >= 0 && z >= 0 && x < N && z < N) dark[z * N + x] = Math.max(dark[z * N + x], near)
    }
    const small = new OffscreenCanvas(N, N), sc = small.getContext('2d')!, data = sc.createImageData(N, N)
    dark.forEach((d, i) => { data.data[i * 4 + 3] = d * 255 })
    sc.putImageData(data, 0, 0)
    const c = document.createElement('canvas')
    c.width = c.height = 512
    const ctx = c.getContext('2d')!
    for (const [blur, alpha] of [[34, 0.7], [12, 0.6]]) { ctx.filter = `blur(${blur}px)`; ctx.globalAlpha = alpha; ctx.drawImage(small, 0, 0, 512, 512) }
    return new THREE.CanvasTexture(c)
  }, [source])
  useEffect(() => () => map.dispose(), [map])
  return <mesh rotation-x={-Math.PI / 2} position-y={-0.003}><planeGeometry args={[4, 4]} /><meshBasicMaterial map={map} transparent opacity={opacity} depthWrite={false} toneMapped={false} /></mesh>
}

/** Collision hulls over the model: see-through amber with their edges drawn. */
function Hulls({ url, source }: { url: string; source: Source }) {
  const [parts, set] = useState<{ fill: THREE.BufferGeometry; edges: THREE.EdgesGeometry }[]>([])
  useEffect(() => {
    let live = true
    hulls(url).then(gs => {
      if (!live) return
      set(gs.map(g => { const fill = source.fit(g); return { fill, edges: new THREE.EdgesGeometry(fill, 20) } }))
    }, () => set([]))
    return () => { live = false }
  }, [url, source])
  useEffect(() => () => parts.forEach(p => { p.fill.dispose(); p.edges.dispose() }), [parts])
  return <>{parts.map((p, i) => <group key={i}>
    <mesh geometry={p.fill} renderOrder={2}><meshBasicMaterial color="#f2b134" transparent opacity={0.16} depthWrite={false} /></mesh>
    <lineSegments geometry={p.edges} renderOrder={3}><lineBasicMaterial color="#f2b134" transparent opacity={0.85} /></lineSegments>
  </group>)}</>
}

interface Props { id: string; url: string; triangles: number; collision?: string; surface?: Surface; reveal?: boolean; onGeometry?: (g: THREE.BufferGeometry) => void }

export function Viewer({ id, url, triangles, collision, surface: forced, reveal = false, onGeometry }: Props) {
  const { source, error } = useSource(url)
  const surface = useStore(s => s.surface), light = useStore(s => s.light)
  const [shown, setShown] = useState<{ url: string; g: THREE.BufferGeometry } | null>(null)
  const report = useRef(onGeometry)
  report.current = onGeometry
  // While the slider moves, work on one size at a time and always jump to the newest.
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (source && id === 'a') frame(source, box.current!.clientWidth / box.current!.clientHeight)
  }, [source, id])
  const want = useRef<{ source: Source; triangles: number; url: string } | null>(null), busy = useRef(false)
  useEffect(() => {
    if (!source) return
    want.current = { source, triangles, url }
    if (busy.current) return
    busy.current = true
    void (async () => {
      while (want.current) {
        const w = want.current
        want.current = null
        const { g, full } = await simplify(w.source, w.triangles)
        setShown({ url: w.url, g })
        report.current?.(g)
        useStore.setState({ fixedPolygons: full })
      }
      busy.current = false
    })()
  }, [source, triangles, url])
  useEffect(() => () => shown?.g.dispose(), [shown])
  const L = LIGHTS[light]
  return (
    <div className="viewer" ref={box}>
      {error && <p className="viewer-note">This model could not be loaded. Check that the GPU PC is on, then select it again.</p>}
      {!error && shown?.url !== url && <p className="viewer-note quiet">Opening model</p>}
      <Canvas dpr={[1, 2]} camera={{ fov: 32, near: 0.05, far: 60, position: shared.position.toArray() }} gl={{ antialias: true }} aria-label="3D model. Drag to turn, scroll to zoom.">
        <hemisphereLight args={['#ffffff', L.ground, L.sky]} />
        <directionalLight position={L.at} intensity={L.key} />
        <directionalLight position={[-4, 2, 3]} intensity={L.fill} />
        <directionalLight position={[-2, 4, -5]} intensity={L.rim} />
        {shown?.url === url && <>
          <Body key={url} geometry={shown.g} surface={forced ?? surface} reveal={reveal} />
          {source && <Shadow source={source} opacity={light === 'even' ? 0.35 : 0.8} />}
          {source && collision && <Hulls url={collision} source={source} />}
        </>}
        <Rig id={id} />
      </Canvas>
    </div>
  )
}
