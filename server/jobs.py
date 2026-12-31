"""Job queue for the one GPU: runs pipeline stages as subprocesses, one job at a time, and tells listeners.

A job's state is the web app's `Run` (web/src/types.ts); events are its `RunEvent`s. Everything is kept in
SQLite, so a restart picks up where it stopped: each stage writes its files into the job folder, and a job
resumes at the stage it was in (a stage that already finished is never run again).
Redis isn't used: it needs WSL or Docker on Windows, and with one GPU an in-process queue does the same job.
"""

import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from . import pipeline

ROOT = Path(__file__).resolve().parent.parent  # the t3d folder: worker/, outputs/
JOBS = ROOT / "outputs" / "jobs"
STEP = re.compile(r"(\d+)/(\d+) \[")  # tqdm: " 12/50 [00:03<00:09"


class Hub:
    def __init__(self, db: Path = JOBS / "jobs.sqlite"):
        JOBS.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db, check_same_thread=False)
        self.db.executescript("""create table if not exists runs (id text primary key, pos real, data text);
                                 create table if not exists models (id text primary key, made real, data text);
                                 create table if not exists timing (stage text primary key, seconds real);""")
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.listeners: list = []  # callables taking an event dict; app.py hands them to asyncio queues
        self.proc: subprocess.Popen | None = None
        self.cancelled: set[str] = set()
        self.runs: list[dict] = [json.loads(d) for (d,) in self.db.execute("select data from runs order by pos")]
        for r in self.runs:  # the server stopped mid-stage: run that stage again
            if r["status"] == "running":
                r["status"] = "queued"
        self.models: list[dict] = [json.loads(d) for (d,) in self.db.execute("select data from models order by made desc")]
        self.seconds = {**pipeline.TYPICAL, **dict(self.db.execute("select stage, seconds from timing"))}
        threading.Thread(target=self.loop, daemon=True).start()

    # ---- state and events ----
    def emit(self, e: dict):
        for f in list(self.listeners):
            f(e)

    def save(self, run: dict | None = None):
        with self.lock:
            if run is not None:
                self.db.execute("insert or replace into runs values (?, ?, ?)",
                                (run["id"], self.runs.index(run) if run in self.runs else 0, json.dumps(run)))
            for i, r in enumerate(self.runs):
                self.db.execute("update runs set pos = ? where id = ?", (i, r["id"]))
            self.db.commit()

    def patch(self, run: dict, **p):
        run.update(p)
        self.emit({"type": "update", "id": run["id"], "patch": p})

    def left(self, run: dict, stage: str, progress: float) -> float:
        rest = run["stages"][run["stages"].index(stage) + 1:]
        return self.seconds.get(stage, 30) * (1 - progress) + sum(self.seconds.get(s, 30) for s in rest)

    def find(self, rid: str) -> dict | None:
        return next((r for r in self.runs if r["id"] == rid), None)

    # ---- requests from the app ----
    def create(self, request: dict) -> str:
        parent = next((m for m in self.models if m["id"] == request.get("from", {}).get("model")), None)
        rid = "r" + uuid.uuid4().hex[:10]
        stages, start = pipeline.stages_for(request)
        d = JOBS / rid
        d.mkdir(parents=True)
        run = {"id": rid, "name": parent["name"] if parent else pipeline.title(request["prompt"]), "request": request,
               "status": "queued", "stages": stages, "stage": stages[0], "progress": 0, "left": 0,
               "detail": "Waiting for its turn", "candidates": [], "chosen": None, "views": [],
               "seconds": {s: self.seconds.get(s, 30) for s in stages}, "total": request["settings"].get("pictures", 4)}
        if parent and start != "prompt":  # redo from a stage: reuse the parent's files before it
            pipeline.copy_inputs(JOBS / parent["job"], d, start)
            run["candidates"] = parent["candidates"] if start != "prompt" else []
            run["chosen"] = None if start == "pick" else parent["chosen"]
            run["views"] = parent["views"] if start == "shape" else []
            run["seed"] = parent.get("seed")
        run["left"] = self.left(run, stages[0], 0)
        with self.lock:
            self.runs.append(run)
            self.save(run)
        self.emit({"type": "run", "run": run})
        self.wake.set()
        return rid

    def pick(self, rid: str, index: int):
        with self.lock:
            run = self.find(rid)
            if not run or not 0 <= index < len(run["candidates"]):
                return False
            self.runs.remove(run)
            self.runs.insert(0, run)  # the person is waiting on this one: ahead of runs not started yet
            run["seed"] = run["candidates"][index]["seed"]
            self.patch(run, chosen=index, status="queued", stage="views", progress=0, detail="Next in line")
            self.save(run)
        self.emit({"type": "order", "ids": [r["id"] for r in self.runs]})
        self.wake.set()
        return True

    def cancel(self, rid: str):
        with self.lock:
            run = self.find(rid)
            if not run:
                return
            if run["status"] == "running":
                self.cancelled.add(rid)
                if self.proc:  # the whole tree: the stage may have started helpers
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True)
            else:
                self.drop(run)

    def reorder(self, ids: list[str]):
        with self.lock:
            self.runs.sort(key=lambda r: ids.index(r["id"]) if r["id"] in ids else len(ids))
            self.save()
        self.emit({"type": "order", "ids": [r["id"] for r in self.runs]})

    def drop(self, run: dict, failed: str | None = None):
        with self.lock:
            if run in self.runs:
                self.runs.remove(run)
            self.db.execute("delete from runs where id = ?", (run["id"],))
            self.db.commit()
        if failed:
            self.emit({"type": "update", "id": run["id"], "patch": {"status": "failed", "detail": failed}})
        self.emit({"type": "removed", "id": run["id"]})

    # ---- the worker ----
    def loop(self):
        while True:
            with self.lock:
                run = next((r for r in self.runs if r["status"] == "queued"), None)
                if run:
                    self.patch(run, status="running")
            if not run:
                self.wake.wait(5)
                self.wake.clear()
                continue
            try:
                self.work(run)
            except Exception as e:  # a stage failed: keep the folder for a look, tell the app
                print(f"run {run['id']} failed: {e}", flush=True)
                self.drop(run, None if run["id"] in self.cancelled else str(e)[-300:])
            self.cancelled.discard(run["id"])

    def work(self, run: dict):
        d = JOBS / run["id"]
        at = "paint" if run["stage"] == "cut" else run["stage"]  # one process does both: start it again
        for stage in run["stages"][run["stages"].index(at):]:
            if stage == "cut":
                continue  # painting and cutting out run in one process (see 'paint')
            if stage == "pick":
                if run["chosen"] is None:
                    if run["request"].get("auto"):  # the Unity plugin: take the suggested picture
                        i = next((i for i, c in enumerate(run["candidates"]) if c.get("suggested")), 0)
                        run["chosen"], run["seed"] = i, run["candidates"][i]["seed"]
                        self.patch(run, chosen=i)
                    else:
                        self.patch(run, status="waiting", stage="pick", progress=0, left=self.left(run, "pick", 0),
                                   detail="Pick the picture to turn into 3D")
                        self.save(run)
                        return
                continue
            t0 = time.time()
            self.patch(run, stage=stage, progress=0, left=self.left(run, stage, 0), detail=pipeline.DETAIL[stage])
            self.save(run)
            self.run_stage(run, stage, pipeline.command(run, stage, d))
            took = time.time() - t0
            self.seconds[stage] = round(0.7 * self.seconds.get(stage, took) + 0.3 * took, 1)  # learn how long it takes
            self.db.execute("insert or replace into timing values (?, ?)", (stage, self.seconds[stage]))
            if stage == "shape":
                self.patch(run, mesh=f"files/{run['id']}/shape/mesh.glb")
        model = pipeline.model(run, d, self.models)
        with self.lock:
            self.models.insert(0, model)
            self.db.execute("insert or replace into models values (?, ?, ?)", (model["id"], time.time(), json.dumps(model)))
            self.db.commit()
        self.drop_quietly(run)
        self.emit({"type": "done", "id": run["id"], "model": model})

    def drop_quietly(self, run):
        with self.lock:
            self.runs.remove(run)
            self.db.execute("delete from runs where id = ?", (run["id"],))
            self.db.commit()

    def run_stage(self, run: dict, stage: str, cmd: list[str]):
        log = open(JOBS / run["id"] / f"{stage}.log", "a", encoding="utf-8")
        self.proc = subprocess.Popen([sys.executable, "-u", "-m", *cmd], cwd=ROOT, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1,
                                     env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        t0, bars, last = time.time(), 0, 0.0
        buf = ""
        while True:
            ch = self.proc.stdout.read(1)
            if not ch:
                break
            if ch not in "\r\n":
                buf += ch
                continue
            line, buf = buf, ""
            if not line.strip():
                continue
            log.write(line + "\n")
            if line.startswith("@@ "):
                self.on_event(run, stage, json.loads(line[3:]))
                continue
            m = STEP.search(line)
            if m:
                k, n = int(m[1]), int(m[2])
                if k == 0 and n > 1:
                    bars += 1
                p, detail = pipeline.progress(stage, run, bars, k, n)
            else:
                p, detail = None, None
            # between progress bars (loading models, saving), creep forward on the learned time, never past 95%
            p = max(p or 0, min(0.95, (time.time() - t0) / max(1, self.seconds.get(stage, 30))), last)
            if p - last > 0.01 or detail:
                last = p
                self.patch(run, progress=round(p, 3), left=round(self.left(run, stage, p)),
                           **({"detail": detail} if detail else {}))
        code = self.proc.wait()
        log.close()
        self.proc = None
        if run["id"] in self.cancelled:
            raise RuntimeError("cancelled")
        if code != 0:
            tail = (JOBS / run["id"] / f"{stage}.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
            raise RuntimeError(f"{pipeline.DETAIL[stage]} failed: " + " | ".join(tail))

    def on_event(self, run: dict, stage: str, e: dict):
        base = f"files/{run['id']}/"
        if "candidate" in e:
            i = e["candidate"]
            c = {"img": base + e["img"], "cut": base + e["cut"], "seed": e["seed"], "ok": e["ok"], "reason": e["reason"]}
            if i < len(run["candidates"]):
                run["candidates"][i] = c
            else:
                run["candidates"].append(c)
            if stage == "paint":
                self.patch(run, stage="cut", detail="Removing backgrounds")
            self.emit({"type": "candidate", "id": run["id"], "index": i, "candidate": c})
        elif "suggested" in e:
            c = run["candidates"][e["suggested"]]
            c["suggested"] = True
            self.emit({"type": "candidate", "id": run["id"], "index": e["suggested"], "candidate": c})
        elif "view" in e:
            v = {"az": e["view"], "img": base + e["img"]}
            run["views"].append(v)
            self.emit({"type": "view", "id": run["id"], "view": v})
        elif "attempt" in e and not e["passed"]:
            self.patch(run, detail="Views disagreed, drawing them again")
        self.save(run)
