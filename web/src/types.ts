export type StageId = 'paint' | 'cut' | 'pick' | 'views' | 'shape' | 'colour' | 'game'

export interface Candidate { img: string; cut?: string; seed: number; ok?: boolean; reason?: string; suggested?: boolean }
export interface View { az: number; img: string }

export interface Settings { pictures: number; seed: number | null; avoid: string; viewSteps: number; detail: 'standard' | 'fine' }

export interface Request {
  prompt: string
  image?: string // object URL or server path; that exact picture becomes the model
  polygons: number
  settings: Settings
  from?: { model: string; stage: 'pick' | 'views' | 'shape' | 'prompt' } // redo or branch
  kind?: 'prop' | 'vehicle' | 'character' // sets the triangle budgets of the detail levels
}

/** Engine-ready files: lighter copies (LODs), collision hulls and the checks they passed. Sizes in metres. */
export interface Lod { mesh: string; triangles: number; texture: number; density: number; mb: number }
export interface Game {
  lods: Lod[]; collision: string; hulls: number; fill: number; size: [number, number, number]; heightSource: string
  checks: { name: string; ok: boolean; detail: string }[]
}

export interface Model {
  id: string; name: string; prompt: string; mesh: string; thumb: string
  polygons: number; match: number; seconds: number; attempts: number
  candidates: Candidate[]; chosen: number; views: View[]; source?: string
  family: string // versions of the same asset share a family
  version: number; note: string
  max?: number // triangles in the finished model, when it has fewer than full detail
  textured?: boolean
  game?: Game
  photos?: boolean // made from the user's own photos; candidates holds them
}

export interface Run {
  id: string; name: string; request: Request
  status: 'queued' | 'running' | 'waiting' | 'failed'
  stages: StageId[]; seconds: Partial<Record<StageId, number>>
  stage: StageId; progress: number; left: number; detail: string
  candidates: Candidate[]; chosen: number | null; views: View[]; mesh?: string
  total?: number // how many pictures will be painted
}

/** Messages on the event stream. The real server sends these over SSE; mock.ts replays recorded runs. */
export type RunEvent =
  | { type: 'run'; run: Run }
  | { type: 'update'; id: string; patch: Partial<Run> }
  | { type: 'candidate'; id: string; index: number; candidate: Candidate }
  | { type: 'view'; id: string; view: View }
  | { type: 'order'; ids: string[] }
  | { type: 'removed'; id: string }
  | { type: 'done'; id: string; model: Model }
  | { type: 'gpu'; gpu: Gpu }
  | { type: 'models'; models: Model[] }

export interface Gpu { totalGb: number; freeGb: number; holder?: string }

export interface Api {
  models(): Promise<Model[]>
  gpu(): Gpu
  subscribe(on: (e: RunEvent) => void): () => void
  create(r: Request): Promise<string>
  pick(run: string, index: number): void
  cancel(run: string): void
  reorder(ids: string[]): void
}
