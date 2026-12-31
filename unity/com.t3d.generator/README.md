# Text to 3D for Unity

Type a prompt in the Editor; the GPU PC makes the model; it lands in `Assets/Generated/` as a prefab.

**Not tested in Unity yet.** Written against Unity 2022.3 and glTFast 6.

## Install
1. Window > Package Manager > + > Add package from disk… > pick this folder's `package.json`.
   glTFast installs with it.
2. Open the SSH tunnel to the GPU PC: `ssh -N -L 8020:127.0.0.1:8020 gpubox`
3. Tools > Text to 3D.

## What you get
- `Assets/Generated/<Name>_<id>/<Name>.prefab`, holding:
  - a `LODGroup` with LOD0 / LOD1 / LOD2, each with its own textures
  - `Collision/`: one convex `MeshCollider` per hull (24, under 255 triangles each)
- Real size in metres, pivot at the bottom centre, front facing +Z.
- The job takes the suggested picture by itself (`auto: true`), so nothing needs picking.
- "Made on the server" lists every finished model; Import brings in any of them.
