"""Text to 3D for the Unreal Editor (5.3+): send a prompt to the job server, import the result into /Game/Generated.

Not tested in Unreal yet. Run inside the editor (Output Log, Python):

    import t3d_unreal
    t3d_unreal.make("wooden treasure chest with brass corners")     # new model
    t3d_unreal.import_model("m1234abcd")                           # a model already on the server

Needs the SSH tunnel to the GPU PC (ssh -N -L 8020:127.0.0.1:8020 gpubox) and the glTF importer (Interchange,
on by default in 5.3+).

What you get: a Static Mesh with LOD0/1/2 from the three .glb files (each with its own textures) and convex
collision. Our collision hulls are separate meshes, and Unreal only reads UCX_ hulls from the same file as
the mesh, so for now Unreal builds its own convex hulls (24 of them, as ours) from LOD0.
"""

import json
import os
import tempfile
import urllib.error
import urllib.request

import unreal

SERVER = "http://127.0.0.1:8020"
DEST = "/Game/Generated"


def _get(path):
    with urllib.request.urlopen(f"{SERVER}{path}", timeout=10) as r:
        return json.loads(r.read())


def _post(path, body):
    req = urllib.request.Request(f"{SERVER}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def make(prompt: str, kind: str = "prop"):
    """Start a job and watch it from the editor's tick, so the editor stays usable."""
    budgets = {"prop": 20_000, "vehicle": 80_000, "character": 30_000}
    job = _post("/api/runs", {"prompt": prompt, "kind": kind, "polygons": budgets[kind], "auto": True})["id"]
    unreal.log(f"Text to 3D: job {job} started")
    state = {"wait": 0.0, "said": ""}

    def tick(dt):
        state["wait"] -= dt
        if state["wait"] > 0:
            return
        state["wait"] = 2.0
        try:
            run = _get(f"/api/runs/{job}")
        except urllib.error.HTTPError:
            unreal.log_warning("Text to 3D: the job was cancelled or failed on the server")
            unreal.unregister_slate_post_tick_callback(handle)
            return
        if run["status"] == "done":
            unreal.unregister_slate_post_tick_callback(handle)
            _import(run["model"])
            return
        text = f"{run['stage']}: {run['detail']} ({round(run['progress'] * 100)}%)"
        if text != state["said"]:
            unreal.log(f"Text to 3D: {text}")
            state["said"] = text

    handle = unreal.register_slate_post_tick_callback(tick)
    return job


def import_model(model_id: str):
    _import(_get(f"/api/models/{model_id}"))


def _download(url_path, folder):
    path = os.path.join(folder, url_path.rsplit("/", 1)[-1])
    urllib.request.urlretrieve(f"{SERVER}/{url_path}", path)
    return path


def _import(model):
    name = "".join(c if c.isalnum() else "_" for c in model["name"]).strip("_")
    folder = tempfile.mkdtemp(prefix="t3d_")
    lods = [_download(L["mesh"], folder) for L in model["game"]["lods"]]
    dest = f"{DEST}/{name}_{model['id']}"

    task = unreal.AssetImportTask()
    task.filename, task.destination_path, task.destination_name = lods[0], dest, name
    task.automated, task.save, task.replace_existing = True, True, True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    mesh = next((a for a in (unreal.load_asset(p) for p in task.imported_object_paths)
                 if isinstance(a, unreal.StaticMesh)), None)
    if mesh is None:
        unreal.log_error(f"Text to 3D: {lods[0]} did not import as a Static Mesh")
        return
    sm = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    for i, path in enumerate(lods[1:], start=1):
        sm.import_lod(mesh, i, path)
    sm.set_convex_decomposition_collisions(mesh, model["game"]["hulls"], 48, 100_000)
    unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    unreal.log(f"Text to 3D: {model['name']} is in {dest} with {len(lods)} LODs")
