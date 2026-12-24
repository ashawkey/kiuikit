import os
import cv2
import torch
import trimesh
import numpy as np
from packaging import version

from typing import Literal, Optional

from torch import Tensor

from kiui.op import safe_normalize, dot

class Mesh:
    """
    A torch-native trimesh class, with support for ``ply/obj/glb`` formats.

    Note:
        This class only supports one mesh with a single texture image (an albedo texture and a metallic-roughness texture).
    """
    def __init__(
        self,
        v: Optional[Tensor] = None,
        f: Optional[Tensor] = None,
        vn: Optional[Tensor] = None,
        fn: Optional[Tensor] = None,
        vt: Optional[Tensor] = None,
        ft: Optional[Tensor] = None,
        vc: Optional[Tensor] = None, # vertex color
        albedo: Optional[Tensor] = None,
        metallicRoughness: Optional[Tensor] = None,
        device: Optional[torch.device] = None,
    ):
        """Init a mesh directly using all attributes.

        Args:
            v (Optional[Tensor]): vertices, float [N, 3]. Defaults to None.
            f (Optional[Tensor]): faces, int [M, 3]. Defaults to None.
            vn (Optional[Tensor]): vertex normals, float [N, 3]. Defaults to None.
            fn (Optional[Tensor]): faces for normals, int [M, 3]. Defaults to None.
            vt (Optional[Tensor]): vertex uv coordinates, float [N, 2]. Defaults to None.
            ft (Optional[Tensor]): faces for uvs, int [M, 3]. Defaults to None.
            vc (Optional[Tensor]): vertex colors, float [N, 3]. Defaults to None.
            albedo (Optional[Tensor]): albedo texture, float [H, W, 3], RGB format. Defaults to None.
            metallicRoughness (Optional[Tensor]): metallic-roughness texture, float [H, W, 3], metallic(Blue) = metallicRoughness[..., 2], roughness(Green) = metallicRoughness[..., 1]. Defaults to None.
            device (Optional[torch.device]): torch device. Defaults to None.
        """
        self.device = device
        self.v = v
        self.vn = vn
        self.vt = vt
        self.f = f
        self.fn = fn
        self.ft = ft
        # will first see if there is vertex color to use
        self.vc = vc
        # only support a single albedo image
        self.albedo = albedo
        # pbr extension, metallic(Blue) = metallicRoughness[..., 2], roughness(Green) = metallicRoughness[..., 1]
        # ref: https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html
        self.metallicRoughness = metallicRoughness

        self.ori_center = 0
        self.ori_scale = 1
    
    def __repr__(self):
        out = '<kiui.mesh.Mesh>'
        if self.v is not None: out += f' v={self.v.shape}'
        if self.f is not None: out += f' f={self.f.shape}'
        if self.vc is not None: out += f' vc={self.vc.shape}'
        if self.albedo is not None: out += f' albedo={self.albedo.shape}'
        if self.metallicRoughness is not None: out += f' metallicRoughness={self.metallicRoughness.shape}'
        return out

    @classmethod
    def load(cls, path, resize=True, clean=False, renormal=True, retex=False, vmap=True, bound=0.9, front_dir='+z', **kwargs):
        """load mesh from path.

        Args:
            path (str): path to mesh file, supports ply, obj, glb.
            clean (bool, optional): perform mesh cleaning at load (e.g., merge close vertices). Defaults to False.
            resize (bool, optional): auto resize the mesh using ``bound`` into [-bound, bound]^3. Defaults to True.
            renormal (bool, optional): re-calc the vertex normals. Defaults to True.
            retex (bool, optional): re-calc the uv coordinates, will overwrite the existing uv coordinates. Defaults to False.
            vmap (bool, optional):  remap vertices based on uv coordinates, so each v correspond to a unique vt. Defaults to True. 
            wotex (bool, optional): do not try to load any texture. Defaults to False.
            bound (float, optional): bound to resize. Defaults to 0.9.
            front_dir (str, optional): front-view direction of the mesh, should be [+-][xyz][ 123]. Defaults to '+z'.
            device (torch.device, optional): torch device. Defaults to None.
        
        Note:
            a ``device`` keyword argument can be provided to specify the torch device. 
            If it's not provided, we will try to use ``'cuda'`` as the device if it's available.

        Returns:
            Mesh: the loaded Mesh object.
        """
        # obj supports face uv, use our own loader for better compatibility
        suffix = os.path.splitext(path)[1].lower()
        if suffix == '.obj':
            mesh = cls.load_obj(path, **kwargs)
        # fbx only supports geometry
        elif suffix == '.fbx':
            mesh = cls.load_fbx(path, **kwargs)
        # trimesh only supports vertex uv, but can load more formats
        else:
            mesh = cls.load_trimesh(path, **kwargs)
        
        # clean
        if clean:
            raise NotImplementedError("Mesh.load(..., clean=True) is no longer supported (kiui.mesh_utils was removed).")

        # auto-normalize
        if resize:
            mesh.auto_size(bound=bound)
        print(f"[INFO] load mesh, v: {mesh.v.shape}, f: {mesh.f.shape}")
        
        # auto-fix normal
        if renormal or mesh.vn is None:
            mesh.auto_normal()
        print(f"[INFO] load mesh, vn: {mesh.vn.shape}, fn: {mesh.fn.shape}")

        # auto-fix texcoords 
        if retex:
            mesh.auto_uv(cache_path=path, vmap=vmap) 
        
        if mesh.vt is not None:
            print(f"[INFO] load mesh, vt: {mesh.vt.shape}, ft: {mesh.ft.shape}")

        # rotate front dir to +z
        if front_dir != "+z":
            # axis switch
            if "-z" in front_dir:
                T = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, -1]], device=mesh.device, dtype=torch.float32)
            elif "+x" in front_dir:
                T = torch.tensor([[0, 0, 1], [0, 1, 0], [1, 0, 0]], device=mesh.device, dtype=torch.float32)
            elif "-x" in front_dir:
                T = torch.tensor([[0, 0, -1], [0, 1, 0], [1, 0, 0]], device=mesh.device, dtype=torch.float32)
            elif "+y" in front_dir:
                T = torch.tensor([[1, 0, 0], [0, 0, 1], [0, 1, 0]], device=mesh.device, dtype=torch.float32)
            elif "-y" in front_dir:
                T = torch.tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]], device=mesh.device, dtype=torch.float32)
            else:
                T = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], device=mesh.device, dtype=torch.float32)
            # rotation (how many 90 degrees)
            if '1' in front_dir:
                T @= torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]], device=mesh.device, dtype=torch.float32) 
            elif '2' in front_dir:
                T @= torch.tensor([[1, 0, 0], [0, -1, 0], [0, 0, 1]], device=mesh.device, dtype=torch.float32) 
            elif '3' in front_dir:
                T @= torch.tensor([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], device=mesh.device, dtype=torch.float32) 
            mesh.v @= T
            mesh.vn @= T

        return mesh

    # load from fbx file
    @classmethod
    def load_fbx(cls, path, device=None):
        """load an ``fbx`` mesh.

        Args:
            path (str): path to mesh.
            device (torch.device, optional): torch device. Defaults to None.
        
        Note:
            We only support loading geometry without texture. Please see [fbxloader](https://github.com/ashawkey/fbxloader) for more details and limitations.
        
        Returns:
            Mesh: the loaded Mesh object.
        """
        assert os.path.splitext(path)[-1].lower() == ".fbx"
        from fbxloader import FBXLoader

        fbx = FBXLoader(path) # load from file or bytes
        _mesh = fbx.export_trimesh()

        mesh = cls()

        # device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        mesh.device = device
        mesh.v = torch.tensor(_mesh.vertices, dtype=torch.float32, device=device)
        mesh.f = torch.tensor(_mesh.faces, dtype=torch.int32, device=device)

        return mesh
        

    # load from obj file
    @classmethod
    def load_obj(cls, path, wotex=False, albedo_path=None, device=None):
        """load an ``obj`` mesh.

        Args:
            path (str): path to mesh.
            wotex (bool, optional): do not try to load any texture. Defaults to False.
            albedo_path (str, optional): path to the albedo texture image, will overwrite the existing texture path if specified in mtl. Defaults to None.
            device (torch.device, optional): torch device. Defaults to None.
        
        Note: 
            We will try to read `mtl` path from `obj`, else we assume the file name is the same as `obj` but with `mtl` extension.
            The `usemtl` statement is ignored, and we only use the last material path in `mtl` file.

        Returns:
            Mesh: the loaded Mesh object.
        """
        assert os.path.splitext(path)[-1].lower() == ".obj"

        mesh = cls()

        # device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        mesh.device = device

        # load obj
        with open(path, "r") as f:
            lines = f.readlines()

        def parse_f_v(fv):
            # pass in a vertex term of a face, return {v, vt, vn} (-1 if not provided)
            # supported forms:
            # f v1 v2 v3
            # f v1/vt1 v2/vt2 v3/vt3
            # f v1/vt1/vn1 v2/vt2/vn2 v3/vt3/vn3
            # f v1//vn1 v2//vn2 v3//vn3
            xs = [int(x) - 1 if x != "" else -1 for x in fv.split("/")]
            xs.extend([-1] * (3 - len(xs)))
            return xs[0], xs[1], xs[2]

        vertices, texcoords, normals = [], [], []
        faces, tfaces, nfaces = [], [], []
        mtl_path = None

        for line in lines:
            split_line = line.split()
            # empty line
            if len(split_line) == 0:
                continue
            prefix = split_line[0].lower()
            # mtllib
            if prefix == "mtllib":
                mtl_path = split_line[1]
            # usemtl
            elif prefix == "usemtl":
                pass # ignored
            # v/vn/vt
            elif prefix == "v":
                vertices.append([float(v) for v in split_line[1:]])
            elif prefix == "vn":
                normals.append([float(v) for v in split_line[1:]])
            elif prefix == "vt":
                val = [float(v) for v in split_line[1:]]
                texcoords.append([val[0], 1.0 - val[1]])
            elif prefix == "f":
                vs = split_line[1:]
                nv = len(vs)
                v0, t0, n0 = parse_f_v(vs[0])
                for i in range(nv - 2):  # triangulate (assume vertices are ordered)
                    v1, t1, n1 = parse_f_v(vs[i + 1])
                    v2, t2, n2 = parse_f_v(vs[i + 2])
                    faces.append([v0, v1, v2])
                    tfaces.append([t0, t1, t2])
                    nfaces.append([n0, n1, n2])

        mesh.v = torch.tensor(vertices, dtype=torch.float32, device=device)
        mesh.vt = (
            torch.tensor(texcoords, dtype=torch.float32, device=device)
            if len(texcoords) > 0
            else None
        )
        mesh.vn = (
            torch.tensor(normals, dtype=torch.float32, device=device)
            if len(normals) > 0
            else None
        )

        mesh.f = torch.tensor(faces, dtype=torch.int32, device=device)
        mesh.ft = (
            torch.tensor(tfaces, dtype=torch.int32, device=device)
            if len(texcoords) > 0
            else None
        )
        mesh.fn = (
            torch.tensor(nfaces, dtype=torch.int32, device=device)
            if len(normals) > 0
            else None
        )

        # The OBJ vertex-color extension stores RGB after XYZ on each v line.
        if mesh.v.shape[1] == 6:
            if not wotex:
                mesh.vc = mesh.v[:, 3:]
            mesh.v = mesh.v[:, :3]

        if not wotex:
            # try to retrieve mtl file
            mtl_path_candidates = []
            if mtl_path is not None:
                mtl_path_candidates.append(os.path.join(os.path.dirname(path), mtl_path))
            mtl_path_candidates.append(os.path.splitext(path)[0] + '.mtl')

            mtl_path = None
            for candidate in mtl_path_candidates:
                if os.path.exists(candidate):
                    mtl_path = candidate
                    break
            
            # if albedo_path is not provided, try retrieve it from mtl
            metallic_path = None
            roughness_path = None
            if mtl_path is not None and albedo_path is None:
                with open(mtl_path, "r") as f:
                    lines = f.readlines()

                for line in lines:
                    split_line = line.split()
                    # empty line
                    if len(split_line) == 0:
                        continue
                    prefix = split_line[0]
                    
                    if "map_Kd" in prefix:
                        # assume relative path!
                        albedo_path = os.path.join(os.path.dirname(mtl_path), split_line[1])
                        print(f"[INFO] load obj mesh: use texture from: {albedo_path}")
                    elif "map_Pm" in prefix:
                        metallic_path = os.path.join(os.path.dirname(mtl_path), split_line[1])
                    elif "map_Pr" in prefix:
                        roughness_path = os.path.join(os.path.dirname(mtl_path), split_line[1])
                    
            # still not found albedo_path, or the path doesn't exist
            if albedo_path is None or not os.path.exists(albedo_path):
                print("[INFO] load obj mesh: failed to load texture!")
                mesh.albedo = None
            else:
                albedo = cv2.imread(albedo_path, cv2.IMREAD_UNCHANGED)
                albedo = cv2.cvtColor(albedo, cv2.COLOR_BGR2RGB)
                albedo = albedo.astype(np.float32) / 255
                print(f"[INFO] load obj mesh: load texture: {albedo.shape}")
                mesh.albedo = torch.tensor(albedo, dtype=torch.float32, device=device)
            
            # try to load metallic and roughness
            if metallic_path is not None and roughness_path is not None:
                print(f"[INFO] load obj mesh: load metallicRoughness from: {metallic_path}, {roughness_path}")
                metallic = cv2.imread(metallic_path, cv2.IMREAD_UNCHANGED)
                metallic = metallic.astype(np.float32) / 255
                roughness = cv2.imread(roughness_path, cv2.IMREAD_UNCHANGED)
                roughness = roughness.astype(np.float32) / 255
                metallicRoughness = np.stack([np.zeros_like(metallic), roughness, metallic], axis=-1)

                mesh.metallicRoughness = torch.tensor(metallicRoughness, dtype=torch.float32, device=device).contiguous()

        return mesh

    @classmethod
    def load_trimesh(cls, path, wotex=False, device=None, process=False):
        """load a mesh using ``trimesh.load()``.

        Can load various formats like ``glb`` and serves as a fallback.

        Note:
            We will try to merge all meshes if the glb contains more than one, 
            but **this may cause the texture to lose**, since we only support one texture image!

        Args:
            path (str): path to the mesh file.
            wotex (bool, optional): do not try to load any texture. Defaults to False.
            device (torch.device, optional): torch device. Defaults to None.

        Returns:
            Mesh: the loaded Mesh object.
        """
        mesh = cls()

        # device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        mesh.device = device

        # use trimesh to load ply/glb
        _data = trimesh.load(path, process=process)
        transform = None
        if isinstance(_data, trimesh.Scene):
            print(f"[INFO] load trimesh: concatenating {len(_data.geometry)} meshes.")
            nodes = list(_data.graph.nodes_geometry)
            if len(nodes) == 1:
                transform, geometry = _data.graph[nodes[0]]
                _mesh = _data.geometry[geometry]
            elif hasattr(_data, 'to_mesh'):
                _mesh = _data.to_mesh()
            else:  # trimesh 3.x: dump also bakes each instance's transform.
                _mesh = _data.dump(concatenate=True)
        else:
            _mesh = _data
        
        # Keep the original visual: in trimesh 3.x even a single mesh copy can
        # drop vertex_attributes['color'] when a texture is also present.
        visual = _mesh.visual
        if transform is not None and not np.array_equal(transform, np.eye(4)):
            _mesh = _mesh.copy()
            _mesh.apply_transform(transform)

        if not wotex:
            if visual.kind == 'vertex':
                vertex_colors = visual.vertex_colors
                vertex_colors = np.array(vertex_colors[..., :3]).astype(np.float32) / 255
                mesh.vc = torch.tensor(vertex_colors, dtype=torch.float32, device=device)
                print(f"[INFO] load trimesh: use vertex color: {mesh.vc.shape}")
            elif visual.kind == 'texture':
                colors = visual.vertex_attributes.get('color')
                if colors is not None:
                    rgb = trimesh.visual.color.to_float(np.asarray(colors)[..., :3])
                    mesh.vc = torch.tensor(rgb, dtype=torch.float32, device=device)
                try:
                    _material = visual.material
                    if isinstance(_material, trimesh.visual.material.PBRMaterial):
                        texture = _material.baseColorTexture
                        # load metallicRoughness if present
                        if _material.metallicRoughnessTexture is not None:
                            metallicRoughness = np.array(_material.metallicRoughnessTexture).astype(np.float32) / 255
                            # NOTE: fix a bug in trimesh that loads metallicRoughness in wrong channels: https://github.com/mikedh/trimesh/issues/2195
                            if version.parse(trimesh.__version__) < version.parse('4.2.2'):
                                metallicRoughness = metallicRoughness[..., [2, 1, 0]]
                            mesh.metallicRoughness = torch.tensor(metallicRoughness, dtype=torch.float32, device=device).contiguous()
                    elif isinstance(_material, trimesh.visual.material.SimpleMaterial):
                        texture = _material.to_pbr().baseColorTexture
                    else:
                        raise NotImplementedError(f"material type {type(_material)} not supported!")
                    if texture is not None:
                        texture = np.asarray(texture, dtype=np.float32) / 255
                        if texture.ndim == 2:
                            texture = texture[..., None].repeat(3, axis=-1)
                        mesh.albedo = torch.tensor(texture[..., :3], dtype=torch.float32, device=device).contiguous()
                        print(f"[INFO] load trimesh: load texture: {texture.shape}")
                # there really can be lots of mysterious errors...
                except Exception:
                    mesh.albedo = None
                    print("[INFO] load trimesh: failed to load texture.")
            else:
                mesh.albedo = None
                print("[INFO] load trimesh: failed to load texture.")

        vertices = _mesh.vertices

        try:
            texcoords = visual.uv.copy()
            texcoords[:, 1] = 1 - texcoords[:, 1]
        except Exception:
            texcoords = None

        try:
            normals = _mesh.vertex_normals
        except Exception:
            normals = None

        # trimesh only support vertex uv...
        faces = tfaces = nfaces = _mesh.faces

        mesh.v = torch.tensor(vertices, dtype=torch.float32, device=device)
        mesh.vt = (
            torch.tensor(texcoords, dtype=torch.float32, device=device)
            if texcoords is not None
            else None
        )
        mesh.vn = (
            torch.tensor(normals, dtype=torch.float32, device=device)
            if normals is not None
            else None
        )

        mesh.f = torch.tensor(faces, dtype=torch.int32, device=device)
        mesh.ft = (
            torch.tensor(tfaces, dtype=torch.int32, device=device)
            if texcoords is not None
            else None
        )
        mesh.fn = (
            torch.tensor(nfaces, dtype=torch.int32, device=device)
            if normals is not None
            else None
        )

        return mesh

    # sample surface (using trimesh)
    def sample_surface(self, count: int):
        """sample points on the surface of the mesh.

        Args:
            count (int): number of points to sample.

        Returns:
            torch.Tensor: the sampled points, float [count, 3].
        """
        _mesh = trimesh.Trimesh(vertices=self.v.detach().cpu().numpy(), faces=self.f.detach().cpu().numpy())
        points, face_idx = trimesh.sample.sample_surface(_mesh, count)
        points = torch.from_numpy(points).float().to(self.device)
        return points

    # aabb
    def aabb(self):
        """get the axis-aligned bounding box of the mesh.

        Returns:
            Tuple[torch.Tensor]: the min xyz and max xyz of the mesh.
        """
        return torch.min(self.v, dim=0).values, torch.max(self.v, dim=0).values

    # unit size
    @torch.no_grad()
    def auto_size(self, bound=0.9, mode: Literal['box', 'sphere'] = 'box'):
        """auto resize the mesh.

        Args:
            bound (float, optional): resizing into ``[-bound, bound]^3``. Defaults to 0.9.
            mode (Literal['box', 'sphere'], optional): the mode to auto resize the mesh. Defaults to 'box'.
        """
        vmin, vmax = self.aabb()
        self.ori_center = (vmax + vmin) / 2
        if mode == 'box':
            self.ori_scale = 2 * bound / torch.max(vmax - vmin).item()
        elif mode == 'sphere':
            radius = torch.max(torch.norm(self.v - self.ori_center, dim=-1)).item()
            self.ori_scale = bound / radius
        self.v = (self.v - self.ori_center) * self.ori_scale

    def auto_normal(self):
        """auto calculate the vertex normals.
        """
        i0, i1, i2 = self.f[:, 0].long(), self.f[:, 1].long(), self.f[:, 2].long()
        v0, v1, v2 = self.v[i0, :], self.v[i1, :], self.v[i2, :]

        face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)

        # Splat face normals to vertices
        vn = torch.zeros_like(self.v)
        vn.scatter_add_(0, i0[:, None].repeat(1, 3), face_normals)
        vn.scatter_add_(0, i1[:, None].repeat(1, 3), face_normals)
        vn.scatter_add_(0, i2[:, None].repeat(1, 3), face_normals)

        # Normalize, replace zero (degenerated) normals with some default value
        vn = torch.where(
            dot(vn, vn) > 1e-20,
            vn,
            torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=vn.device),
        )
        vn = safe_normalize(vn)

        self.vn = vn
        self.fn = self.f

    def auto_uv(self, cache_path=None, vmap=True):
        """auto calculate the uv coordinates.

        Args:
            cache_path (str, optional): path to save/load the uv cache as a npz file, this can avoid calculating uv every time when loading the same mesh, which is time-consuming. Defaults to None.
            vmap (bool, optional): remap vertices based on uv coordinates, so each v correspond to a unique vt (necessary for formats like gltf). 
                Usually this will duplicate the vertices on the edge of uv atlas. Defaults to True.
        """
        # try to load cache
        if cache_path is not None:
            cache_path = os.path.splitext(cache_path)[0] + "_uv.npz"
        if cache_path is not None and os.path.exists(cache_path):
            data = np.load(cache_path)
            vt_np, ft_np, vmapping = data["vt"], data["ft"], data["vmapping"]
        else:
            import xatlas

            v_np = self.v.detach().cpu().numpy()
            f_np = self.f.detach().int().cpu().numpy()
            atlas = xatlas.Atlas()
            atlas.add_mesh(v_np, f_np)
            chart_options = xatlas.ChartOptions()
            # chart_options.max_iterations = 4
            atlas.generate(chart_options=chart_options)
            vmapping, ft_np, vt_np = atlas[0]  # [N], [M, 3], [N, 2]

            # save to cache
            if cache_path is not None:
                np.savez(cache_path, vt=vt_np, ft=ft_np, vmapping=vmapping)
        
        vt = torch.from_numpy(vt_np.astype(np.float32)).to(self.device)
        ft = torch.from_numpy(ft_np.astype(np.int32)).to(self.device)
        self.vt = vt
        self.ft = ft

        if vmap:
            vmapping = torch.from_numpy(vmapping.astype(np.int64)).long().to(self.device)
            self.align_v_to_vt(vmapping)
    
    def remap_uv(self, v):
        """ remap uv texture (vt) to other surface.

        Args:
            v (torch.Tensor): the target mesh vertices, float [N, 3].
        """

        assert self.vt is not None

        if self.v.shape[0] != self.vt.shape[0]:
            self.align_v_to_vt()

        # find the closest face for each vertex
        import cubvh 
        BVH = cubvh.cuBVH(self.v, self.f)
        dist, face_id, uvw = BVH.unsigned_distance(v, return_uvw=True)

        # get original uv
        faces = self.f[face_id].long()
        vt0 = self.vt[faces[:, 0]]
        vt1 = self.vt[faces[:, 1]]
        vt2 = self.vt[faces[:, 2]]

        # calc new uv
        vt = vt0 * uvw[:, 0:1] + vt1 * uvw[:, 1:2] + vt2 * uvw[:, 2:3]

        return vt

    
    def align_v_to_vt(self, vmapping=None):
        """Remap positions, vertex colors and per-position normals to vt/ft.

        Args:
            vmapping (np.ndarray, optional): the mapping relationship from f to ft. Defaults to None.
        """
        if vmapping is None:
            ft = self.ft.view(-1).long()
            f = self.f.view(-1).long()
            vmapping = torch.zeros(self.vt.shape[0], dtype=torch.long, device=self.device)
            vmapping[ft] = f # scatter, randomly choose one if index is not unique

        self.v = self.v[vmapping]
        if self.vc is not None:
            self.vc = self.vc[vmapping]
        self.f = self.ft
        
        if self.vn is not None:
            self.vn = self.vn[vmapping]
            self.fn = self.ft

    def to(self, device):
        """move all tensor attributes to device.

        Args:
            device (torch.device): target device.

        Returns:
            Mesh: self.
        """
        self.device = device
        for name in ["v", "f", "vn", "fn", "vt", "ft", "albedo", "vc", "metallicRoughness"]:
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(self, name, tensor.to(device))
        return self
    
    def write(self, path):
        """write the mesh to a path.

        Args:
            path (str): path to write, supports ply, obj and glb.
        """
        suffix = os.path.splitext(path)[1].lower()
        if suffix == '.ply':
            self.write_ply(path)
        elif suffix == '.obj':
            self.write_obj(path)
        elif suffix in ('.glb', '.gltf'):
            self.write_glb(path)
        else:
            raise NotImplementedError(f"format {path} not supported!")
    
    def write_ply(self, path):
        """write the mesh in ply format. Only for geometry!

        Args:
            path (str): path to write.
        """

        if self.albedo is not None:
            print('[WARN] ply format does not support exporting texture, will ignore!')

        v_np = self.v.detach().cpu().numpy()
        f_np = self.f.detach().cpu().numpy()

        _mesh = trimesh.Trimesh(vertices=v_np, faces=f_np)
        _mesh.export(path)


    def _gltf_geometry(self):
        """Build a single glTF index stream without changing the source mesh."""
        faces = self.f.detach().cpu().numpy()
        if self.v is None or faces.ndim != 2 or faces.shape[1] != 3 or not faces.size:
            raise ValueError("glTF export requires a nonempty triangle mesh")

        attributes = {}
        face_indices = {}
        for name, values, indices in (
            ("POSITION", self.v, self.f), ("TEXCOORD_0", self.vt, self.ft),
            ("NORMAL", self.vn, self.fn),
        ):
            if values is None:
                continue
            if indices is None and len(values) != len(self.v):
                raise ValueError(f"{name} needs face indices when not per-vertex")
            idx = faces if indices is None or indices is self.f else indices.detach().cpu().numpy()
            if (idx.shape != faces.shape or not np.issubdtype(idx.dtype, np.integer)
                    or idx.min() < 0 or idx.max() >= len(values)):
                raise ValueError(f"invalid glTF face indices for {name}")
            attributes[name] = values.detach().cpu().numpy()
            face_indices[name] = idx

        if self.vc is not None and len(self.vc) != len(self.v):
            raise ValueError("vertex colors must have one entry per position")
        colors = self.vc.detach().cpu().numpy() if self.vc is not None else None

        # Keep the original vertex order on already-aligned meshes. Otherwise two
        # corners can share an output vertex only if *all* their indices agree.
        if any(len(attributes[k]) != len(self.v) or not np.array_equal(idx, faces)
               for k, idx in face_indices.items()):
            keys = np.column_stack([idx.ravel() for idx in face_indices.values()])
            corners, inverse = np.unique(keys, axis=0, return_inverse=True)
            faces = inverse.reshape(faces.shape)
            for column, name in enumerate(face_indices):
                attributes[name] = attributes[name][corners[:, column]]
            if colors is not None:
                colors = colors[corners[:, 0]]  # vertex colors follow positions
        if colors is not None:
            attributes["COLOR_0"] = colors
        return faces, attributes

    def write_glb(self, path):
        """Write one glTF/GLB primitive, preserving face-corner attributes."""
        import pygltflib as gl

        faces, attributes = self._gltf_geometry()
        has_image = self.albedo is not None or self.metallicRoughness is not None
        if has_image and self.vt is None:
            raise ValueError("exporting a glTF texture requires UV coordinates")

        primitive = gl.Primitive(attributes=gl.Attributes())
        gltf = gl.GLTF2(
            scene=0, scenes=[gl.Scene(nodes=[0])], nodes=[gl.Node(mesh=0)],
            meshes=[gl.Mesh(primitives=[primitive])],
        )
        blob = bytearray()

        def add_view(data, target=None):
            blob.extend(b"\0" * (-len(blob) % 4))
            gltf.bufferViews.append(gl.BufferView(
                buffer=0, byteOffset=len(blob), byteLength=len(data), target=target,
            ))
            blob.extend(data)
            return len(gltf.bufferViews) - 1

        def add_accessor(array, kind, component, target):
            gltf.accessors.append(gl.Accessor(
                bufferView=add_view(array.tobytes(), target), componentType=component,
                count=len(array), type=kind, min=array.min(axis=0).tolist(),
                max=array.max(axis=0).tolist(),
            ))
            return len(gltf.accessors) - 1

        primitive.indices = add_accessor(faces.astype("<u4").reshape(-1, 1), gl.SCALAR,
                                         gl.UNSIGNED_INT, gl.ELEMENT_ARRAY_BUFFER)
        for name, values in attributes.items():
            width, kind = (2, gl.VEC2) if name == "TEXCOORD_0" else (3, gl.VEC3)
            if values.ndim != 2 or values.shape[1] != width:
                raise ValueError(f"glTF {name} must have shape [N, {width}]")
            accessor = add_accessor(values.astype('<f4', copy=False), kind, gl.FLOAT, gl.ARRAY_BUFFER)
            setattr(primitive.attributes, name, accessor)

        def add_texture(image):
            rgb = (image.detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
            ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError("could not encode glTF texture")
            gltf.images.append(gl.Image(bufferView=add_view(png.tobytes()), mimeType="image/png"))
            gltf.textures.append(gl.Texture(sampler=0, source=len(gltf.images) - 1))
            return gl.TextureInfo(index=len(gltf.textures) - 1, texCoord=0)

        if has_image:
            gltf.samplers.append(gl.Sampler(magFilter=gl.LINEAR, minFilter=gl.LINEAR_MIPMAP_LINEAR,
                                            wrapS=gl.REPEAT, wrapT=gl.REPEAT))
        # A neutral material also lets readers such as trimesh 3.x retain UVs
        # and float vertex colors when no texture images are attached.
        if self.vt is not None or self.vc is not None:
            pbr = gl.PbrMetallicRoughness(metallicFactor=0.0, roughnessFactor=1.0)
            if self.albedo is not None:
                pbr.baseColorTexture = add_texture(self.albedo)
            if self.metallicRoughness is not None:
                pbr.metallicFactor = 1.0
                pbr.metallicRoughnessTexture = add_texture(self.metallicRoughness)
            gltf.materials.append(gl.Material(pbrMetallicRoughness=pbr, doubleSided=True))
            primitive.material = 0

        gltf.buffers.append(gl.Buffer(byteLength=len(blob)))
        gltf.set_binary_blob(bytes(blob))
        gltf.save(path)

    def write_obj(self, path):
        """write the mesh in obj format. Will also write the texture and mtl files.

        Args:
            path (str): path to write.
        """

        stem, suffix = os.path.splitext(path)
        if suffix.lower() != '.obj':
            raise ValueError('write_obj expects a path ending in .obj')
        mtl_path = stem + '.mtl'
        albedo_path = stem + '_albedo.png'
        metallic_path = stem + '_metallic.png'
        roughness_path = stem + '_roughness.png'

        v_np = self.v.detach().cpu().numpy()
        vt_np = self.vt.detach().cpu().numpy() if self.vt is not None else None
        vn_np = self.vn.detach().cpu().numpy() if self.vn is not None else None
        f_np = self.f.detach().cpu().numpy()
        ft_np = self.ft.detach().cpu().numpy() if self.ft is not None else None
        fn_np = self.fn.detach().cpu().numpy() if self.fn is not None else None

        if self.vc is not None:
            v_np = np.concatenate([v_np, self.vc.detach().cpu().numpy()], axis=1)

        with open(path, "w") as fp:
            fp.write(f"mtllib {os.path.basename(mtl_path)} \n")

            for vertex in v_np:
                fp.write('v ' + ' '.join(map(str, vertex)) + '\n')

            if vt_np is not None:
                for v in vt_np:
                    fp.write(f"vt {v[0]} {1 - v[1]} \n")

            if vn_np is not None:
                for v in vn_np:
                    fp.write(f"vn {v[0]} {v[1]} {v[2]} \n")

            fp.write("usemtl defaultMat \n")
            for i in range(len(f_np)):
                fp.write(
                    f'f {f_np[i, 0] + 1}/{ft_np[i, 0] + 1 if ft_np is not None else ""}/{fn_np[i, 0] + 1 if fn_np is not None else ""} \
                             {f_np[i, 1] + 1}/{ft_np[i, 1] + 1 if ft_np is not None else ""}/{fn_np[i, 1] + 1 if fn_np is not None else ""} \
                             {f_np[i, 2] + 1}/{ft_np[i, 2] + 1 if ft_np is not None else ""}/{fn_np[i, 2] + 1 if fn_np is not None else ""} \n'
                )

        with open(mtl_path, "w") as fp:
            fp.write("newmtl defaultMat \n")
            fp.write("Ka 1 1 1 \n")
            fp.write("Kd 1 1 1 \n")
            fp.write("Ks 0 0 0 \n")
            fp.write("Tr 1 \n")
            fp.write("illum 1 \n")
            fp.write("Ns 0 \n")
            if self.albedo is not None:
                fp.write(f"map_Kd {os.path.basename(albedo_path)} \n")
            if self.metallicRoughness is not None:
                # ref: https://en.wikipedia.org/wiki/Wavefront_.obj_file#Physically-based_Rendering
                fp.write(f"map_Pm {os.path.basename(metallic_path)} \n")
                fp.write(f"map_Pr {os.path.basename(roughness_path)} \n")

        if self.albedo is not None:
            albedo = self.albedo.detach().cpu().numpy()
            albedo = (albedo * 255).astype(np.uint8)
            cv2.imwrite(albedo_path, cv2.cvtColor(albedo, cv2.COLOR_RGB2BGR))
        
        if self.metallicRoughness is not None:
            metallicRoughness = self.metallicRoughness.detach().cpu().numpy()
            metallicRoughness = (metallicRoughness * 255).astype(np.uint8)
            cv2.imwrite(metallic_path, metallicRoughness[..., 2])
            cv2.imwrite(roughness_path, metallicRoughness[..., 1])

    def clone(self):
        """clone the mesh.

        Returns:
            Mesh: the cloned Mesh object.
        """
        mesh = Mesh()
        mesh.device = self.device
        for name in ["v", "f", "vn", "fn", "vt", "ft", "vc", "albedo", "metallicRoughness"]:
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(mesh, name, tensor.clone())
        return mesh