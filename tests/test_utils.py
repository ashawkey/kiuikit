import pytest

from kiui.utils import batch_process_files, read_image, write_image


def test_single_item_directory_is_not_a_single_file(tmp_path):
    source, output = tmp_path / 'source', tmp_path / 'output'
    source.mkdir()
    output.mkdir()
    (source / 'a.txt').write_text('input')
    batch_process_files(str.upper, str(source), str(output), in_format=['.txt'])
    assert (output / 'a.txt').read_text() == 'INPUT'


def test_new_output_directory_for_text_batch(tmp_path):
    source, output = tmp_path / 'source', tmp_path / 'output'
    source.mkdir()
    for name in ('a.txt', 'b.txt'):
        (source / name).write_text('input')
    batch_process_files(str.upper, str(source), str(output), in_format=['.txt'])
    assert sorted(p.read_text() for p in output.iterdir()) == ['INPUT', 'INPUT']


def test_uint16_grayscale_modes(tmp_path):
    np = pytest.importorskip('numpy')
    cv2 = pytest.importorskip('cv2')
    path = str(tmp_path / 'gray.png')
    pixels = np.array([[0, 32768, 65535]], dtype=np.uint16)
    assert cv2.imwrite(path, pixels)
    image = read_image(path, mode='float')
    assert image.dtype == np.float32
    np.testing.assert_allclose(image, pixels / 65535, atol=1e-7)
    np.testing.assert_array_equal(read_image(path, mode='uint8'), [[0, 128, 255]])
    np.testing.assert_array_equal(read_image(path, mode='unchanged'), pixels)


def test_uint16_alpha_composited_at_native_precision(tmp_path):
    np = pytest.importorskip('numpy')
    cv2 = pytest.importorskip('cv2')
    path = str(tmp_path / 'alpha.png')
    assert cv2.imwrite(path, np.array([[[0, 0, 65535, 32768]]], dtype=np.uint16))
    np.testing.assert_array_equal(read_image(path, mode='uint8'), [[[255, 127, 127]]])
    native = read_image(path, mode='unchanged')
    assert native.dtype == np.uint16
    np.testing.assert_array_equal(native, [[[65535, 32767, 32767]]])


def test_uint16_alpha_native_rounding(tmp_path):
    np = pytest.importorskip('numpy')
    cv2 = pytest.importorskip('cv2')
    path = str(tmp_path / 'blend.png')
    assert cv2.imwrite(path, np.array([[[3, 3, 3, 32768]]], dtype=np.uint16))
    np.testing.assert_array_equal(read_image(path, mode='unchanged'), [[[32769, 32769, 32769]]])


def test_hdr_values_and_alpha_are_preserved(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENCV_IO_ENABLE_OPENEXR', '1')
    np = pytest.importorskip('numpy')
    cv2 = pytest.importorskip('cv2')
    path = str(tmp_path / 'hdr.exr')
    if not cv2.haveImageWriter('.exr'):
        pytest.skip('OpenEXR codec unavailable')
    assert cv2.imwrite(path, np.array([[[0.5, 2.0, 4.0, 0.25]]], dtype=np.float32))
    np.testing.assert_array_equal(read_image(path, mode='unchanged', order='RGBA'), [[[4, 2, 0.5, 0.25]]])
    np.testing.assert_array_equal(read_image(path, mode='float'), [[[1.75, 1.25, 0.875]]])


def test_image_write_failure_is_reported(tmp_path, monkeypatch):
    np = pytest.importorskip('numpy')
    cv2 = pytest.importorskip('cv2')
    monkeypatch.setattr(cv2, 'imwrite', lambda *args: False)
    with pytest.raises(OSError, match='image.png'):
        write_image(str(tmp_path / 'image.png'), np.zeros((2, 2), dtype=np.uint8))
