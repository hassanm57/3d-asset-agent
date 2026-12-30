"""Attach an engine-ready asset folder (from worker.make_game_asset) to a model in the web app's demo library.

    python tools/add_game_asset.py <key> <game_dir>
The model <key> must already be in web/public/demo/demo.json (build_demo_data.py or add_photo_model.py).
Its main mesh becomes LOD0; the LODs, collision hulls and checks show in the app's inspector.
"""
import base64, json, sys
from pathlib import Path

from build_demo_data import OUT

key, game = sys.argv[1], Path(sys.argv[2])
meta = json.loads(next(game.glob("*.json")).read_text())
d = OUT / key
d.mkdir(parents=True, exist_ok=True)


def wrap(src: Path, name: str) -> str:
    (d / name).write_text(json.dumps({"glb": base64.b64encode(src.read_bytes()).decode()}))
    return f"demo/{key}/{name}"


lods = [{"mesh": wrap(game / L["file"], f"lod{i}.json"), "triangles": L["triangles"], "texture": L["texture"],
         "density": L["texel_density_px_per_m"], "mb": L["mb"]} for i, L in enumerate(meta["lods"])]
f = OUT / "demo.json"
items = json.loads(f.read_text())
item = next(i for i in items if i["key"] == key)
item.update({"mesh": lods[0]["mesh"], "max": lods[0]["triangles"], "textured": True,
             "game": {"lods": lods, "collision": wrap(game / meta["collision"]["file"], "collision.json"),
                      "hulls": meta["collision"]["hulls"], "fill": meta["collision"]["fill"], "size": meta["size_m"],
                      "heightSource": meta["height_source"], "checks": meta["checks"]}})
f.write_text(json.dumps(items))
print(f"{item['name']}: {len(lods)} LODs, {meta['collision']['hulls']} hulls, "
      f"{sum(c['ok'] for c in meta['checks'])}/{len(meta['checks'])} checks pass")
