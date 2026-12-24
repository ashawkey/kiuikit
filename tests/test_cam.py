import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from kiui.cam import OrbitCamera, get_rays, look_at, perspective_to_intr


@pytest.mark.parametrize("opengl", [True, False])
@pytest.mark.parametrize("position", [(3., 0., 0.), (0., 3., 0.)])
def test_rotated_camera_center_ray_reaches_target(opengl, position):
    position = np.array(position)
    target = np.zeros(3)
    pose = np.eye(4)
    pose[:3, :3] = look_at(position, target, opengl=opengl)
    pose[:3, 3] = position
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)
    origins, directions = get_rays(pose, 3, 5, 60, opengl=opengl)
    np.testing.assert_allclose(origins[1, 2] + np.linalg.norm(position) * directions[1, 2], target, atol=1e-6)


def test_intrinsics_agree_with_projection_for_odd_resolution():
    cam = OrbitCamera(9, 7)
    np.testing.assert_allclose(perspective_to_intr(cam.perspective, 9, 7), cam.intrinsics)
