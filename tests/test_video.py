import os
import shutil
import subprocess

import pytest

from kiui import video


@pytest.fixture
def media(tmp_path):
    if not all(shutil.which(binary) for binary in ("ffmpeg", "ffprobe")):
        pytest.skip("requires system ffmpeg and ffprobe")

    def make(count=24, ext="mp4"):
        path = tmp_path / f"source.{ext}"
        # Different first and last pictures, using only a native software codec.
        shades = (20 if i == 0 else 210 if i == count - 1 else 128 for i in range(count))
        frames = b"".join(bytes([shade]) * (64 * 48) for shade in shades)
        flags = ["-movflags", "+faststart"] if ext == "mp4" else []
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "64x48",
            "-r", "12", "-i", "pipe:0", "-c:v", "mpeg4", "-threads", "1", *flags, path,
        ], input=frames, check=True)
        return path

    return make


@pytest.mark.parametrize("alias", ["literal", "relative", "hard", "soft"])
def test_never_overwrite_input(media, monkeypatch, alias):
    src = media()
    monkeypatch.chdir(src.parent)
    target = src.name if alias == "literal" else "./" + src.name
    if alias in {"hard", "soft"}:
        target = "alias.mp4"
        (os.link if alias == "hard" else os.symlink)(src, target)
    original = src.read_bytes()
    with pytest.raises(ValueError, match="same file"):
        video.resize_video(src.name, target, overwrite=True)
    assert src.read_bytes() == original


def test_overwrite_cli_and_failed_encode(media, tmp_path):
    src = media()
    dst = tmp_path / "result.mkv"
    dst.write_bytes(b"keep this")
    args = ["resize", str(src), str(dst), "--width", "32"]
    with pytest.raises(SystemExit) as exc:
        video.main(args)
    assert exc.value.code != 0 and dst.read_bytes() == b"keep this"
    with pytest.raises(subprocess.CalledProcessError):
        video.resize_video(src, dst, codec="not_an_encoder", overwrite=True)
    assert dst.read_bytes() == b"keep this" and set(tmp_path.iterdir()) == {src, dst}
    video.main([*args, "--overwrite"])
    assert video.get_video_info(dst)["width"] == 32


def test_default_preview_collision(media):
    src = media()
    dst = src.with_name("source_preview.mp4")
    dst.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        video.preview_video(src)
    assert dst.read_bytes() == b"existing"


@pytest.mark.parametrize("step, durations", [(2, [2]), (1, [1, 1]), (0.75, [0.75, 0.75])])
def test_uniform_drop_last(media, tmp_path, step, durations):
    src = media()
    out = tmp_path / "clips"
    video.split_video(src, out, [], uniform=step, drop_last=True)
    files = sorted(out.iterdir())
    assert [video.get_video_info(p)["duration"] for p in files] == pytest.approx(durations)


def test_split_preflights_last_clip(media, tmp_path, monkeypatch):
    src = media()
    last = tmp_path / "source_001_1.mp4"
    last.write_bytes(b"keep")
    monkeypatch.setattr(video, "_run_ffmpeg_quietly", lambda _: pytest.fail("encoded before preflight"))
    with pytest.raises(FileExistsError):
        video.split_video(src, tmp_path, [], uniform=1)
    assert last.read_bytes() == b"keep" and set(tmp_path.iterdir()) == {src, last}


def test_split_late_failure_preserves_whole_batch(media, tmp_path, monkeypatch):
    src = media()
    first = tmp_path / "source_000_1.mp4"
    first.write_bytes(b"keep")
    run = video._run_ffmpeg_quietly

    def encode(cmd):
        if float(cmd[cmd.index("-ss") + 1]) > 0:
            raise ValueError("second encode failed")
        run(cmd)

    monkeypatch.setattr(video, "_run_ffmpeg_quietly", encode)
    with pytest.raises(ValueError, match="second encode failed"):
        video.split_video(src, tmp_path, [], uniform=1, overwrite=True)
    assert first.read_bytes() == b"keep" and set(tmp_path.iterdir()) == {src, first}


@pytest.mark.parametrize("frames,ext", [(1, "mp4"), (2, "mp4"), (24, "mp4"), (2, "mkv")])
def test_upsample_keeps_endpoints_and_duration(media, tmp_path, frames, ext):
    src = media(frames, ext)
    dst = tmp_path / "out.mp4"
    video.resize_video(src, dst, fps=24, crf=8)
    info = video.get_video_info(dst)
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", dst, "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ])
    assert len(raw) == frames * 2 * 64 * 48
    assert info["fps"] == 24 and info["duration"] == pytest.approx(frames / 12, abs=0.001)
    assert raw[0] == pytest.approx(20, abs=4)
    assert raw[-1] == pytest.approx(20 if frames == 1 else 210, abs=4)


@pytest.mark.parametrize("ext", ["mp4", "mkv"])
def test_truncated_input_not_published(media, tmp_path, ext):
    src = media(48, ext)
    src.write_bytes(src.read_bytes()[:src.stat().st_size * 2 // 3])
    dst = tmp_path / "old.mp4"
    dst.write_bytes(b"keep")
    with pytest.raises((subprocess.CalledProcessError, ValueError)):
        video.resize_video(src, dst, overwrite=True)
    assert dst.read_bytes() == b"keep" and set(tmp_path.iterdir()) == {src, dst}


def test_no_video_packets_not_published(media, tmp_path, monkeypatch):
    src = media()
    dst = tmp_path / "old.mp4"
    dst.write_bytes(b"keep")

    def encode_empty(cmd):
        subprocess.run([*cmd[:-1], "-frames:v", "0", cmd[-1]], check=True)

    monkeypatch.setattr(video, "_run_ffmpeg_quietly", encode_empty)
    with pytest.raises(ValueError, match="no video packets"):
        video.resize_video(src, dst, overwrite=True)
    assert dst.read_bytes() == b"keep" and set(tmp_path.iterdir()) == {src, dst}


def test_write_video_overwrite(tmp_path):
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    dst = tmp_path / "array.avi"
    dst.write_bytes(b"old")
    frames = np.zeros((2, 48, 64, 3), dtype=np.uint8)
    with pytest.raises(FileExistsError):
        video.write_video(str(dst), frames, 12)
    with pytest.raises(ValueError):
        video.write_video(str(dst), frames, 12, codec="ZZZZ", overwrite=True)
    assert dst.read_bytes() == b"old" and set(tmp_path.iterdir()) == {dst}
    video.write_video(str(dst), frames, 12, codec="MJPG", overwrite=True)
    assert video.read_video(str(dst), "uint8")[0].shape == frames.shape
