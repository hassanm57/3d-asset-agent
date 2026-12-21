# Web app: decisions (2026-12-21)

Answers from the user before any UI work. Phase 3 (game-ready meshes) is paused while this is built.

| Topic | Decision |
|---|---|
| Users | One person, home network only, no login |
| Reference image | v1: turn that exact image into 3D (skips SDXL). After v1: style guide through IP-Adapter, tested separately |
| Run flow | Pauses once so the user picks a candidate, then runs to the end |
| Polygons | Presets plus exact number before a run, and a live slider afterwards that doesn't re-run GPU steps |
| Look | Quiet pro tool, dark, feel of Apple's pro apps; accent colour is the designer's choice |
| Layout | Big 3D viewer fills the screen, controls float around it, past models in a strip or drawer |
| Progress | Real pictures appear as each stage finishes, with a stage line and time left, over SSE |
| Devices | Desktop first; on a phone you can start, follow and view |
| Viewer tools | Colour, clay, wireframe, lighting presets, side-by-side compare with linked cameras |
| Redo | Other candidate, redo 6 views, redo shape, edit prompt and branch |
| Queue | Visible, reorder and cancel, continues with the browser closed |
| Download | GLB |
| Technical settings | Hidden under Advanced |
| llama.cpp | Warn when video memory is taken; never stop anything |
| Stack | React + TypeScript + Vite + react-three-fiber; FastAPI on the GPU PC |
| Build order | Clickable mockup with real assets, feedback, then the real app |

## Known constraints
- Colour is stored per vertex, so low polygon counts also blur colour until UV textures exist (Phase 3).
- MV-Adapter expects a front-on reference; an uploaded three-quarter picture will give weaker views.
- Hunyuan3D-2 is non-commercial and region-restricted, so the app stays private.
