# Mesh

`kiui.mesh.Mesh` provides a PyTorch-native triangle mesh implementation supporting `.obj`, `.ply`, `.glb`/`.gltf`, and `.fbx` (geometry) files.

### Examples

```python
import torch
import kiui
from kiui.mesh import Mesh

# load mesh
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mesh = Mesh.load('model.glb', device=device)

# inspect attributes
kiui.lo(mesh.v, mesh.f, mesh.albedo, mesh.vt, mesh.ft, mesh.vn, mesh.fn)

# write mesh (can change format)
mesh.write('model.obj')
```


### Export behavior

- GLB and glTF have one index per triangle corner. `Mesh.write()` builds a local vertex table from position, UV and normal indices (`f`, `ft`, `fn`), preserving UV seams, hard normals and vertex RGB without changing the source mesh. If `ft` or `fn` is omitted, the corresponding attribute must be per-position.
- UVs can be exported without any images. Base-color and metallic-roughness images are optional independently; either image requires UVs. `.glb` embeds the data, while `.gltf` writes a sibling `.bin` file.
- OBJ writes vertex colors as `v x y z r g b`. Its `.mtl` and optional texture files are placed beside the OBJ, replacing only the final `.obj` suffix; existing outputs with those names will be overwritten.

### glTF import and round trips

`Mesh.load()` reads glTF through trimesh. For a single mesh with both `COLOR_0` and a base-color texture, it reads the vertex RGB and image separately, including when the node has a transform. When `retex=True` splits a vertex at a UV seam, each copy keeps the original vertex's RGB.

A primitive with `TEXCOORD_0` but **no material** is valid glTF. On trimesh 3.23.5 the reader does not expose those UVs: `Mesh.load()` returns `vt=None, ft=None`, so re-export cannot recover them. This differs from having a material with **no texture**: `Mesh.write()` emits a neutral material for UV-only meshes, and those UVs round-trip. Merging multiple scene nodes/materials is a separate trimesh operation and may lose visual attributes.

### API

.. automodule:: kiui.mesh
   :members:
