"""HTTP API for the web app and the Unity/Unreal plugins. Runs on the GPU PC:

    .venv\\Scripts\\python.exe -m uvicorn server.app:app --host 127.0.0.1 --port 8020

127.0.0.1 only: reach it from the laptop through an SSH tunnel (ssh -N -L 8020:127.0.0.1:8020 gpubox),
so nothing new is opened on the network and no firewall rule is needed.

    GET    /api/models               finished models, newest first
    GET    /api/runs                 queued, running and waiting jobs
    GET    /api/runs/{id}            one job (plugins poll this)
    GET    /api/models/{id}          one model
    POST   /api/runs                 {prompt, polygons, settings, kind?, auto?, from?} -> {id}
    POST   /api/runs/{id}/pick       {index}
    DELETE /api/runs/{id}            cancel
    POST   /api/order                {ids}
    GET    /api/gpu                  {totalGb, freeGb, holder?}
    GET    /api/events               server-sent events: the RunEvent messages in web/src/types.ts
    GET    /files/{job}/...          job files (pictures, views, meshes, LODs, collision)
"""

import asyncio
import json
import subprocess
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .jobs import JOBS, Hub

app = FastAPI(title="text-to-3d")
hub = Hub()
app.mount("/files", StaticFiles(directory=JOBS), name="files")


class Settings(BaseModel):
    pictures: int = Field(4, ge=1, le=8)
    seed: int | None = None
    avoid: str = ""
    viewSteps: int = Field(50, ge=10, le=80)
    detail: str = "standard"


class From(BaseModel):
    model: str
    stage: str = Field(pattern="^(pick|views|shape|prompt)$")


class Request(BaseModel):
    prompt: str = Field(min_length=1, max_length=400)
    polygons: int = Field(20_000, ge=1_000, le=200_000)
    settings: Settings = Settings()
    kind: str = Field("prop", pattern="^(prop|vehicle|character)$")
    auto: bool = False  # take the suggested picture without waiting (plugins)
    from_: From | None = Field(None, alias="from")


class Pick(BaseModel):
    index: int


class Order(BaseModel):
    ids: list[str]


@app.get("/api/models")
def models():
    return hub.models


@app.get("/api/models/{mid}")
def one_model(mid: str):
    m = next((m for m in hub.models if m["id"] == mid), None)
    if not m:
        raise HTTPException(404, "no such model")
    return m


@app.get("/api/runs")
def runs():
    return hub.runs


@app.get("/api/runs/{rid}")
def one_run(rid: str):
    """A job, or {status: 'done', model} once finished, or 404 if it was cancelled or failed."""
    r = hub.find(rid)
    if r:
        return r
    m = next((m for m in hub.models if m.get("job") == rid), None)
    if m:
        return {"id": rid, "status": "done", "model": m}
    raise HTTPException(404, "no such job (cancelled or failed)")


@app.post("/api/runs")
def create(req: Request):
    body = req.model_dump(by_alias=True, exclude_none=True)
    if req.from_ and not any(m["id"] == req.from_.model for m in hub.models):
        raise HTTPException(404, "no such model to redo")
    return {"id": hub.create(body)}


@app.post("/api/runs/{rid}/pick")
def pick(rid: str, p: Pick):
    if not hub.pick(rid, p.index):
        raise HTTPException(400, "no such job or picture")
    return {"ok": True}


@app.delete("/api/runs/{rid}")
def cancel(rid: str):
    hub.cancel(rid)
    return {"ok": True}


@app.post("/api/order")
def order(o: Order):
    hub.reorder(o.ids)
    return {"ok": True}


_gpu = {"at": 0.0, "value": {"totalGb": 16, "freeGb": 16}}


@app.get("/api/gpu")
def gpu():
    if time.time() - _gpu["at"] > 3:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.split(",")
            total, used = float(out[0]) / 1024, float(out[1]) / 1024
            v = {"totalGb": round(total, 1), "freeGb": round(total - used, 1)}
            # Windows (WDDM) often reports each program's memory as [N/A]: then only the total is known
            apps = subprocess.run(["nvidia-smi", "--query-compute-apps=process_name,used_memory", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
            mine = any(r["status"] == "running" for r in hub.runs)
            sized = [(n, float(m)) for n, m in (a.rsplit(",", 1) for a in apps if "," in a) if m.strip().isdigit()]
            if not mine and used > 3:  # the desktop itself takes 1-2 GB
                big = max(sized, key=lambda a: a[1], default=None)
                v["holder"] = big[0].strip().split("\\")[-1].removesuffix(".exe") if big else "another program"
            _gpu.update(at=time.time(), value=v)
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            pass
    return _gpu["value"]


@app.get("/api/events")
async def events():
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    push = lambda e: loop.call_soon_threadsafe(q.put_nowait, e)
    hub.listeners.append(push)

    async def stream():
        try:
            for r in list(hub.runs):  # what's going on right now, then live changes
                yield f"data: {json.dumps({'type': 'run', 'run': r})}\n\n"
            while True:
                try:
                    e = await asyncio.wait_for(q.get(), 15)
                    yield f"data: {json.dumps(e)}\n\n"
                except asyncio.TimeoutError:
                    yield ": still here\n\n"  # keeps proxies and the tunnel from closing an idle stream
        finally:
            hub.listeners.remove(push)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
