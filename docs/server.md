# Job server (Phase 4)

One FastAPI process on the GPU PC runs every job, one at a time. The web app, the Unity plugin and the
Unreal script all talk to it.

```
web app ─┐                         GPU PC
Unity   ─┼─ SSH tunnel :8020 ──▶ server/app.py ──▶ worker scripts, one at a time
Unreal  ─┘                         │
                                   └─ outputs/jobs/<id>/   files of each job + jobs.sqlite
```

## Start
On the GPU PC (from `C:\Users\dell\t3d`):
```
.venv\Scripts\python.exe -m uvicorn server.app:app --host 127.0.0.1 --port 8020
```
From the laptop, with the GPU PC's port kept private:
```
ssh -f -N -L 8020:127.0.0.1:8020 gpubox
cd web && VITE_SERVER=1 npm run dev
```
Without `VITE_SERVER=1` the web app replays the recorded demo jobs, as before.

## A job
| Stage | Runs | Waits for free video memory |
|---|---|---|
| paint + cut | `gen_views --until candidates` (SDXL, BiRefNet) | 10.5 GB |
| pick | nothing: waits for a person, or takes the suggested picture (`auto`) | |
| views | `gen_views --pick <seed>` (MV-Adapter) | 14 GB |
| shape | `gen_shape` (Hunyuan3D-2mv) | 7 GB |
| colour | `texture_from_photos` with the 6 views | 2 GB |
| game | `make_game_asset`: LODs, collision, checks | |

- Each stage's files stay in the job folder. A redo ("new views", "new shape") copies the parent's earlier
  files and starts at that stage. A restart picks up at the stage it was in.
- Progress comes from the scripts' `@@ {json}` lines (pictures, views) and their progress bars. Between
  bars it moves on the learned time of each stage.
- If another program holds video memory (llama-server, for one), the job waits and says who holds it.
  Starting MV-Adapter short of memory made Windows spill into system RAM: 1 step in 3 minutes, against 50
  steps in about a minute.

## Why no Redis
The plan said Redis. Redis on Windows needs WSL or Docker, and with one GPU an in-process queue saved to
SQLite does the same job.
