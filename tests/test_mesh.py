"""CPU round trips for the optional mesh I/O dependencies."""
import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
cv2 = pytest.importorskip('cv2')
trimesh = pytest.importorskip('trimesh')
pytest.importorskip('packaging')

from kiui.mesh import Mesh


@pytest.fixture
def mesh():
    return Mesh(
        v=torch.tensor([[0., 0, 0], [1., 0, 0], [1., 1, 0], [0., 1, 1]]),
        f=torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32),
        vt=torch.tensor([[0., 0], [1., 0], [1., 1], [0., 1]]),
        ft=torch.tensor([[1, 0, 2], [0, 2, 1]], dtype=torch.int32),
        vn=torch.tensor([[0., 0, 1], [0., 1, 0]]),
        fn=torch.tensor([[0, 0, 0], [1, 1, 1]], dtype=torch.int32),
        vc=torch.tensor([[1., 0, 0], [0., 1, 0], [0., 0, 1], [1., 1, 0]]),
        device='cpu',
    )


def read_gltf(path):
    gl = pytest.importorskip('pygltflib')
    doc = gl.GLTF2().load(str(path))
    data = (path.parent / doc.buffers[0].uri).read_bytes() if path.suffix == '.gltf' else doc.binary_blob()
    assert len(data) >= doc.buffers[0].byteLength

    def view(index):
        v = doc.bufferViews[index]
        start = v.byteOffset or 0
        assert start % 4 == 0 and start + v.byteLength <= len(data)
        return data[start:start + v.byteLength]

    def accessor(index):
        a = doc.accessors[index]
        width = {gl.SCALAR: 1, gl.VEC2: 2, gl.VEC3: 3, gl.VEC4: 4}[a.type]
        dtype = {gl.FLOAT: '<f4', gl.UNSIGNED_INT: '<u4', gl.UNSIGNED_BYTE: 'u1'}[a.componentType]
        values = np.frombuffer(view(a.bufferView), dtype, offset=a.byteOffset or 0).reshape(a.count, width)
        return values.astype(np.float32) / 255 if a.normalized else values

    return doc, doc.meshes[0].primitives[0], accessor, view


@pytest.mark.parametrize('ext', ['.glb', '.gltf'])
@pytest.mark.parametrize('num_uvs', [3, 4], ids=['shared-uv', 'equal-count-permuted-uv'])
def test_gltf_corner_indices_without_mutation(tmp_path, mesh, ext, num_uvs):
    pytest.importorskip('pygltflib')
    mesh.vt = mesh.vt[:num_uvs]
    if num_uvs == len(mesh.v):
        mesh.vn = mesh.vn.repeat(2, 1)  # all table lengths match; corner indices still differ
    mesh.vc[0, 1] = 0.125  # cannot be stored exactly as a normalized byte
    before = {k: (v, v.clone()) for k, v in vars(mesh).items() if torch.is_tensor(v)}
    path = tmp_path / ('seams' + ext)
    mesh.write(path)
    for name, (original, snapshot) in before.items():
        assert getattr(mesh, name) is original
        torch.testing.assert_close(original, snapshot)

    doc, primitive, accessor, _ = read_gltf(path)
    assert not doc.images and not doc.textures
    corners = accessor(primitive.indices).reshape(-1, 3)
    for name, values, ids in [('POSITION', mesh.v, mesh.f), ('COLOR_0', mesh.vc, mesh.f),
                              ('TEXCOORD_0', mesh.vt, mesh.ft), ('NORMAL', mesh.vn, mesh.fn)]:
        actual = accessor(getattr(primitive.attributes, name))[corners]
        np.testing.assert_array_equal(actual, values[ids.long()].numpy())

    # Exercise the public loader as well as an independent decode of the file.
    pytest.importorskip('PIL')
    loaded = Mesh.load(path, resize=False, renormal=False, device='cpu')
    torch.testing.assert_close(loaded.vc[loaded.f.long()], mesh.vc[mesh.f.long()])
    torch.testing.assert_close(loaded.vt[loaded.ft.long()], mesh.vt[mesh.ft.long()])


@pytest.mark.parametrize('ext', ['.glb', '.gltf'])
@pytest.mark.parametrize('albedo,mr', [(True, False), (False, True), (True, True)])
def test_gltf_independent_images(tmp_path, mesh, ext, albedo, mr):
    pytest.importorskip('pygltflib')
    rgb = torch.tensor([[[1., 0., 0.], [0., 1., 1.]]])
    mesh.albedo = rgb if albedo else None
    mesh.metallicRoughness = 1 - rgb if mr else None
    path = tmp_path / ('images' + ext)
    mesh.write(path)
    doc, prim, accessor, view = read_gltf(path)
    colors = accessor(prim.attributes.COLOR_0)[accessor(prim.indices).reshape(-1, 3)]
    np.testing.assert_array_equal(colors[..., :3], mesh.vc[mesh.f.long()].numpy())
    pbr = doc.materials[prim.material].pbrMetallicRoughness
    assert len(doc.images) == len(doc.textures) == int(albedo) + int(mr)
    assert pbr.metallicFactor == int(mr)
    for info, expected in [(pbr.baseColorTexture, mesh.albedo),
                           (pbr.metallicRoughnessTexture, mesh.metallicRoughness)]:
        if expected is None:
            assert info is None
        else:
            image = doc.images[doc.textures[info.index].source]
            pixels = cv2.imdecode(np.frombuffer(view(image.bufferView), np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(pixels[..., ::-1], (expected.numpy() * 255).astype(np.uint8))


def test_retex_vmapping_duplicates_vertex_colors(tmp_path, mesh):
    pytest.importorskip('pygltflib')
    src = tmp_path / 'colored.obj'
    mesh.write(src)
    # A cached atlas gives a deterministic UV seam without requiring xatlas.
    vmapping = [3, 0, 1, 2, 0]
    np.savez(tmp_path / 'colored_uv.npz', vmapping=vmapping, vt=np.zeros((5, 2)),
             ft=[[1, 2, 3], [4, 3, 0]])
    split = Mesh.load(src, retex=True, resize=False, device='cpu')
    torch.testing.assert_close(split.v, mesh.v[vmapping])
    torch.testing.assert_close(split.vc, mesh.vc[vmapping])
    out = tmp_path / 'split.glb'
    split.write(out)
    _, prim, accessor, _ = read_gltf(out)
    colors = accessor(prim.attributes.COLOR_0)[accessor(prim.indices).reshape(-1, 3)]
    np.testing.assert_array_equal(colors, mesh.vc[mesh.f.long()].numpy())


def test_external_uv_without_material(tmp_path, mesh):
    gl = pytest.importorskip('pygltflib')
    path = tmp_path / 'no_material.glb'
    mesh.vc = None
    mesh.write(path)
    doc = gl.GLTF2().load(path)
    doc.meshes[0].primitives[0].material = None
    doc.materials.clear()
    doc.save(path)
    _, prim, accessor, _ = read_gltf(path)
    expected = mesh.vt[mesh.ft.long()]
    np.testing.assert_array_equal(accessor(prim.attributes.TEXCOORD_0)[accessor(prim.indices).reshape(-1, 3)], expected)

    loaded = Mesh.load(path, resize=False, device='cpu')
    if loaded.vt is None:  # trimesh 3.23.5 discards this attribute on import.
        raw = next(iter(trimesh.load(path, process=False).geometry.values()))
        assert getattr(raw.visual, 'uv', None) is None and 'TEXCOORD_0' not in raw.vertex_attributes
        assert loaded.ft is None
    else:
        torch.testing.assert_close(loaded.vt[loaded.ft.long()], expected)


@pytest.mark.parametrize('translation', [0., 5.])
def test_textured_color_readback(tmp_path, mesh, translation):
    gl = pytest.importorskip('pygltflib')
    pytest.importorskip('PIL')
    mesh.albedo = torch.tensor([[[1., 0., 0.], [0., 1., 1.]]])
    mesh.vc[0, 1] = 0.125
    path = tmp_path / 'textured.glb'
    mesh.write(path)
    doc = gl.GLTF2().load(path)
    doc.nodes[0].translation = [translation, 0., 0.]
    doc.save(path)
    loaded = Mesh.load(path, resize=False, device='cpu')
    faces = loaded.f.long()
    torch.testing.assert_close(loaded.v[faces], mesh.v[mesh.f.long()] + torch.tensor([translation, 0., 0.]))
    torch.testing.assert_close(loaded.vc[faces], mesh.vc[mesh.f.long()])
    torch.testing.assert_close(loaded.vt[loaded.ft.long()], mesh.vt[mesh.ft.long()])
    torch.testing.assert_close(loaded.albedo, mesh.albedo)


def test_gltf_vertex_colors_without_uv(tmp_path, mesh):
    pytest.importorskip('pygltflib')
    pytest.importorskip('PIL')
    mesh.vt = mesh.ft = mesh.vn = mesh.fn = None
    path = tmp_path / 'colors.glb'
    mesh.write(path)
    loaded = Mesh.load(path, device='cpu', resize=False)
    torch.testing.assert_close(loaded.v[loaded.f.long()], mesh.v[mesh.f.long()])
    torch.testing.assert_close(loaded.vc[loaded.f.long()], mesh.vc[mesh.f.long()])


def test_gltf_implicit_per_position_attributes(tmp_path, mesh):
    pytest.importorskip('pygltflib')
    mesh.ft = mesh.fn = None
    mesh.vn = torch.tensor([[0., 0., 1.]]).repeat(len(mesh.v), 1)
    path = tmp_path / 'aligned.glb'
    mesh.write(path)
    _, prim, accessor, _ = read_gltf(path)
    np.testing.assert_array_equal(accessor(prim.indices).reshape(-1, 3), mesh.f.numpy())
    np.testing.assert_array_equal(accessor(prim.attributes.TEXCOORD_0), mesh.vt.numpy())
    np.testing.assert_array_equal(accessor(prim.attributes.NORMAL), mesh.vn.numpy())


def test_gltf_rejects_texture_without_uv_before_overwrite(tmp_path, mesh):
    pytest.importorskip('pygltflib')
    mesh.vt = mesh.ft = None
    mesh.albedo = torch.zeros(1, 1, 3)
    path = tmp_path / 'existing.glb'
    path.write_bytes(b'original')
    with pytest.raises(ValueError, match='UV'):
        mesh.write(path)
    assert path.read_bytes() == b'original'


def test_obj_companions_and_vertex_colors(tmp_path, mesh):
    folder = tmp_path / 'models.obj'
    folder.mkdir()
    wrong = tmp_path / 'models.mtl'
    wrong.mkdir()
    sentinel = wrong / 'small.mtl'
    sentinel.write_text('unrelated')
    mesh.albedo = torch.ones(1, 2, 3)
    mesh.metallicRoughness = torch.tensor([[[0., 1., 0.], [0., 0., 1.]]])
    path = folder / 'small.obj'
    mesh.write(path)
    assert sentinel.read_text() == 'unrelated'
    assert {f.name for f in folder.iterdir()} == {
        'small.obj', 'small.mtl', 'small_albedo.png', 'small_metallic.png', 'small_roughness.png',
    }
    loaded = Mesh.load_obj(path, device='cpu')
    for name in ['v', 'vc', 'f', 'vt', 'ft', 'vn', 'fn', 'albedo', 'metallicRoughness']:
        torch.testing.assert_close(getattr(loaded, name), getattr(mesh, name))


def test_obj_uppercase_suffix_does_not_overwrite_geometry(tmp_path, mesh):
    path = tmp_path / 'asset.obj.copy.OBJ'
    mesh.write_obj(path)
    assert (tmp_path / 'asset.obj.copy.mtl').is_file()
    assert path.read_text().splitlines()[0].strip() == 'mtllib asset.obj.copy.mtl'
    loaded = Mesh.load(path, device='cpu', resize=False, renormal=False)
    torch.testing.assert_close(loaded.vc, mesh.vc)


def test_scene_load_bakes_instance_transforms(tmp_path):
    tri = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False)
    scene = trimesh.Scene()
    scene.add_geometry(tri, geom_name='tri', node_name='first')
    shift = np.eye(4)
    shift[0, 3] = 5
    scene.graph.update(frame_to='second', geometry='tri', matrix=shift)
    path = tmp_path / 'instances.glb'
    path.write_bytes(scene.export(file_type='glb'))
    loaded = Mesh.load(path, device='cpu', resize=False)
    xs = loaded.v[loaded.f.long()][..., 0].numpy()
    np.testing.assert_array_equal(np.sort(xs.flatten()), [0, 0, 1, 5, 5, 6])
