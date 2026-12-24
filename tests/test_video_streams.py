import shutil
import subprocess

import pytest

from kiui import video


pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="requires system ffmpeg and ffprobe",
)


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", *args])


def test_upsample_uses_same_video_stream_for_frames_and_duration(tmp_path):
    src, dst = tmp_path / "tracks.mp4", tmp_path / "resized.mp4"
    ffmpeg(
        "-f", "lavfi", "-i", "color=black:s=32x32:r=8:d=0.5",
        "-f", "lavfi", "-i", "color=white:s=48x48:r=8:d=2",
        "-map", "0:v", "-map", "1:v", "-disposition:v:0", "0",
        "-disposition:v:1", "default", "-c:v", "mpeg4", src,
    )

    video.resize_video(src, dst, fps=16)

    info = video.get_video_info(dst)
    assert info["fps"] == 16
    assert info["video_duration"] == pytest.approx(0.5)
    shades = ffmpeg("-i", dst, "-vf", "scale=1:1", "-pix_fmt", "gray",
                    "-threads:v", "1", "-f", "rawvideo", "pipe:1")
    assert len(shades) == 8 and max(shades) < 32  # v:0 is black, not the white default track.


def test_split_does_not_make_audio_only_tail(tmp_path):
    src, out = tmp_path / "with_audio.mp4", tmp_path / "clips"
    ffmpeg(
        "-f", "lavfi", "-i", "color=s=32x32:r=25:d=1",
        "-f", "lavfi", "-i", "sine=duration=1.01",
        "-c:v", "mpeg4", "-c:a", "aac", src,
    )

    video.split_video(src, out, [], uniform=1)

    clip, = out.glob("*.mp4")
    info = video.get_video_info(clip)
    assert info["num_frames"] == 25
    assert info["video_duration"] == pytest.approx(1)


def test_resize_local_file_uri_preserves_overwrite_guard(tmp_path):
    src, dst = tmp_path / "source.mp4", tmp_path / "resized.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=s=32x32:r=4:d=1", "-c:v", "mpeg4", src)
    uri = src.as_uri()
    original = src.read_bytes()

    video.resize_video(uri, dst)
    assert video.get_video_info(dst)["num_frames"] == 4
    with pytest.raises(ValueError, match="same file"):
        video.resize_video(uri, src, overwrite=True)
    assert src.read_bytes() == original
