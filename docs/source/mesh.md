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


### API

.. automodule:: kiui.mesh
   :members:
