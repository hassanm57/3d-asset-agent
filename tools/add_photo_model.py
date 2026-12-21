"""Add a model made from photos to the web app's demo library.

    python tools/add_photo_model.py <key> "<Name>" "<description>" <painted_dir> <photos_dir> <seconds>
Run after build_demo_data.py. <painted_dir> has model.glb (or mesh_color.glb) and cameras.json.
"""
import base64, json, sys
from pathlib import Path

from build_demo_data import OUT, pic

key, name, prompt, painted, photos, seconds = sys.argv[1:]
painted, d = Path(painted), OUT / key
glb = painted / "model.glb" if (painted / "model.glb").exists() else painted / "mesh_color.glb"  # textured, or point colours
head = glb.read_bytes()[12:]
gltf = json.loads(head[8:8 + int.from_bytes(head[:4], "little")])
tris = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
cams = json.loads((painted / "cameras.json").read_text())
d.mkdir(parents=True, exist_ok=True)
cands = [{"img": (p := pic(Path(photos) / f"{n}.png", d / f"{n}.webp", 560)), "cut": p, "seed": i, "ok": True}
         for i, n in enumerate(n for n in cams if (Path(photos) / f"{n}.png").exists())]  # mirrored helper pictures are left out
(d / "mesh.json").write_text(json.dumps({"glb": base64.b64encode(glb.read_bytes()).decode()}))
item = {"key": key, "name": name, "prompt": prompt, "photos": True, "candidates": cands, "views": [],
        "thumb": cands[0]["img"], "mesh": f"demo/{key}/mesh.json", "attempts": 1, "textured": glb.name == "model.glb", "max": tris,
        "match": sum(c["iou"] for c in cams.values()) / len(cams), "seconds": {"shape": float(seconds)}}
f = OUT / "demo.json"
items = [i for i in json.loads(f.read_text()) if i["key"] != key]
f.write_text(json.dumps([item, *items]))
print(name, "added,", len(items) + 1, "models")
