import sys
from types import SimpleNamespace

import pytest

from kiui import render


def test_non_square_ssaa(monkeypatch):
    np = pytest.importorskip('numpy')
    cv2 = pytest.importorskip('cv2')
    monkeypatch.setattr(render, 'cv2', cv2, raising=False)
    image = np.zeros((32, 64, 3), dtype=np.float32)
    image[:, 32:] = 1
    out = render._resolve_size(image, width=32, height=16)
    assert out.shape == (16, 32, 3)
    assert not out[:, :16].any()
    assert out[:, 16:].all()


@pytest.mark.parametrize('has_maps', [False, True], ids=['untextured', 'maps-without-uv'])
def test_pbr_step_without_uv(monkeypatch, has_maps):
    np = pytest.importorskip('numpy')
    torch = pytest.importorskip('torch')
    cv2 = pytest.importorskip('cv2')
    from kiui.op import safe_normalize

    camera = SimpleNamespace(pose=np.eye(4), perspective=np.eye(4))
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    material = torch.zeros(1, 1, 3) if has_maps else None
    mesh = SimpleNamespace(v=torch.tensor([[0., 0., -1.], [1., 0., -1.], [0., 1., -1.]]),
                           vn=torch.tensor([[0., 0., 1.]] * 3), f=faces, fn=faces,
                           vt=None, ft=None, vc=None, albedo=material, metallicRoughness=material)

    # Every sample hits the first vertex: both the view and the normal point along +Z.
    def interpolate(attr, rast, faces):
        return attr[:, :1, None].expand(*rast.shape[:3], -1), None

    lookup_shapes = []

    def texture(tex, uv, **kwargs):
        assert tex is gui.FG_LUT  # Without UVs, neither material map may be sampled.
        lookup_shapes.append(tuple(uv.shape))
        return uv * 0.25

    dr = SimpleNamespace(RasterizeCudaContext=lambda: None,
                         rasterize=lambda ctx, pos, faces, size: (torch.ones(1, *size, 4), None),
                         antialias=lambda alpha, *args: alpha, interpolate=interpolate, texture=texture)
    light = lambda direction, roughness=None: torch.ones_like(direction)
    timer = SimpleNamespace(record=lambda: None, elapsed_time=lambda end: 1.)
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self: self)
    monkeypatch.setattr(torch.cuda, 'Event', lambda **kw: timer)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(render, '_load_render_deps', lambda: None)
    monkeypatch.setitem(sys.modules, 'envlight', SimpleNamespace(EnvLight=lambda *a, **kw: light))
    for name, value in {
        'np': np, 'torch': torch, 'cv2': cv2, 'F': torch.nn.functional, 'dr': dr,
        'safe_normalize': safe_normalize, 'OrbitCamera': lambda *a, **kw: camera,
        'Mesh': SimpleNamespace(load=lambda *a, **kw: mesh),
    }.items():
        monkeypatch.setattr(render, name, value, raising=False)

    gui = render.GUI(SimpleNamespace(W=5, H=3, ssaa=2, wogui=True, mode='pbr', pbr=True,
                                     envmap=None, radius=3, fovy=60, mesh='test',
                                     front_dir='+z', force_cuda_rast=True))
    assert gui.mode == 'pbr'
    assert gui.render_buffer.shape == (3, 5, 3)
    gui.step()
    assert lookup_shapes == [(1, 6, 10, 2)]  # SSAA height and width, not a flattened column.
    assert gui.render_buffer.shape == (3, 5, 3)
    np.testing.assert_allclose(gui.render_buffer, 0.5)  # White base, FG=(0.25, 0.25), unit light.
