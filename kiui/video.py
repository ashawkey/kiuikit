from __future__ import annotations

import os
import subprocess
import json
import math
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from rich.console import Console
from rich.table import Table

if TYPE_CHECKING:
    from numpy import ndarray
    from torch import Tensor


def read_video(
    path: str,
    mode: Literal["float", "uint8", "torch", "tensor"] = "float",
) -> Tuple[Union[ndarray, Tensor], float]:
    """Read a video file into a tensor / numpy array.

    Args:
        path: Path to the video file.
        mode: Returned data type.
            - ``"uint8"``: uint8 numpy array, [T, H, W, 3], range [0, 255]
            - ``"float"``: float32 numpy array, [T, H, W, 3], range [0, 1]
            - ``"torch"`` / ``"tensor"``: float32 torch tensor, [T, H, W, 3], range [0, 1]

    Returns:
        video: Video frames in the requested format.
        fps: Frames per second of the video.
    """

    import cv2
    import numpy as np

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # OpenCV reads in BGR; convert to RGB by default.
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    if len(frames) == 0:
        raise ValueError(f"no frames read from video: {path}")

    video = np.stack(frames, axis=0)  # [T, H, W, 3], uint8

    if mode == "uint8":
        return video, float(fps)
    elif mode == "float":
        return video.astype(np.float32) / 255.0, float(fps)
    elif mode in ["torch", "tensor"]:
        import torch

        return torch.from_numpy(video.astype(np.float32) / 255.0), float(fps)
    else:
        raise ValueError(f"Unknown read_video mode {mode}")


def _check_video_outputs(paths: Sequence[Path], overwrite: bool, source: Optional[Path]) -> None:
    source_stat = source.stat() if source is not None else None
    existing = set()
    for path in paths:
        try:
            st = path.stat()
        except FileNotFoundError:
            if not path.is_symlink():
                continue
        else:
            if source_stat is not None and os.path.samestat(source_stat, st):
                raise ValueError(f"input and output are the same file: {path}")
            identity = (st.st_dev, st.st_ino)
            if identity in existing:
                raise ValueError(f"output paths refer to the same file: {path}")
            existing.add(identity)
        if not overwrite:
            raise FileExistsError(f"output exists: {path} (use overwrite=True or --overwrite)")
        if not path.is_file():
            raise ValueError(f"not a regular output file: {path}")


@contextmanager
def _staged_video_outputs(paths: Sequence[Path], overwrite: bool, source: Optional[Path] = None):
    """Stage single-file videos on the destination filesystem (one parent per batch)."""
    _check_video_outputs(paths, overwrite, source)
    parent = paths[0].parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".kiui-", dir=parent) as directory:
        staging = Path(directory).absolute()
        staged = [staging / f"{i}{p.suffix}" for i, p in enumerate(paths)]
        yield staged  # the caller must finish encoding and validating every file
        if set(staging.iterdir()) != set(staged):
            raise ValueError("expected one self-contained video file per output")
        _check_video_outputs(paths, overwrite, source)
        for tmp, path in zip(staged, paths):
            if overwrite:
                os.replace(tmp, path)
            else:
                # Atomic create-if-absent: even a file created since preflight is safe.
                os.link(tmp, path)


def write_video(
    path: str,
    video: Union[Tensor, ndarray],
    fps: float,
    order: Literal["RGB", "BGR"] = "RGB",
    codec: str = "mp4v",
    *,
    overwrite: bool = False,
) -> None:
    """Write a video from frames.

    Args:
        path: Path to write the video file.
        video: Video frames, [T, H, W, C] where C is 3 or 4.
            Can be numpy array (uint8 or float in [0, 1]) or torch tensor.
        fps: Frames per second.
        order: Channel order of the input frames, ``"RGB"`` or ``"BGR"``.
        codec: FourCC codec string for OpenCV, e.g. ``"mp4v"``, ``"XVID"``.
        overwrite: Replace an existing file only after a successful write.
    """

    import cv2
    import numpy as np

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.is_tensor(video):
        video = video.detach().cpu().numpy()

    if video.ndim == 3:
        video = video[None, ...]  # [H, W, C] -> [1, H, W, C]
    if video.ndim != 4:
        raise ValueError(f"write_video expects [T, H, W, C], got shape {video.shape}")

    if video.dtype == np.float32 or video.dtype == np.float64:
        video = np.clip(video, 0.0, 1.0)
        video = (video * 255.0).astype(np.uint8)

    T, H, W, C = video.shape
    if C not in (3, 4):
        raise ValueError(f"write_video expects 3 or 4 channels, got {C}")

    if not T:
        raise ValueError("write_video needs at least one frame")
    fourcc = cv2.VideoWriter_fourcc(*codec)
    with _staged_video_outputs([Path(path)], overwrite) as (tmp,):
        writer = cv2.VideoWriter(str(tmp), fourcc, fps, (W, H))
        try:
            if not writer.isOpened():
                raise ValueError(f"cannot open video writer: {path} (codec {codec})")
            for frame in video:
                if C == 4:
                    frame = frame[..., :3]  # drop alpha
                if order == "RGB":
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                writer.write(frame)
        finally:
            writer.release()
        cap = cv2.VideoCapture(str(tmp))
        try:
            if not cap.read()[0]:
                raise ValueError(f"no readable video frame written to {path}")
        finally:
            cap.release()


def _video_input(path: str) -> Tuple[str, Optional[Path]]:
    """Return the FFmpeg input name and, only for local files, its filesystem path."""
    name = os.fspath(path)
    if isinstance(path, str) and ":" in name and not os.path.splitdrive(name)[0]:
        uri = urlsplit(name)
        if uri.scheme == "file" and uri.netloc.lower() in ("", "localhost"):
            name = os.path.abspath(url2pathname(uri.path))
        elif uri.scheme:
            return name, None
    return name, Path(name)


def get_video_info(path: str) -> Dict[str, Any]:
    """Inspect a video file using ffprobe and return metadata.

    Requires ffmpeg / ffprobe to be installed in the system.

    Args:
        path: Path to the video file.

    Returns:
        dict with keys:
            - path
            - width, height
            - fps
            - duration (container, seconds), video_duration (stream, seconds or 0 if unknown)
            - codec
            - codec_tag (fourcc / sample entry, e.g. ``"hvc1"`` or ``"hev1"``)
            - bitrate (bits per second)
            - filesize (bytes)
            - num_frames
            - raw_size (uncompressed RGB size in bytes)
            - compression_ratio (raw_size / filesize)
    """

    input_name, local_path = _video_input(path)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,codec_name,codec_tag_string,avg_frame_rate,nb_frames,duration:format=duration,bit_rate",
        "-of",
        "json",
        input_name,
    ]

    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)

    if not data.get("streams"):
        raise ValueError(f"no video stream in {path}")
    stream = data["streams"][0]
    fmt = data["format"]

    width = int(stream["width"])
    height = int(stream["height"])
    codec = stream.get("codec_name", "unknown")
    codec_tag = stream.get("codec_tag_string", None)

    fps_str = stream.get("avg_frame_rate", "0/0")
    num, den = fps_str.split("/")
    fps = float(num) / float(den) if float(den) != 0 else 0.0

    duration = float(fmt.get("duration", 0.0))
    video_duration = float(stream.get("duration", 0.0))
    bitrate = int(fmt.get("bit_rate", 0))

    nb_frames_str = stream.get("nb_frames", None)
    if nb_frames_str is not None and nb_frames_str not in ("0", ""):
        num_frames = int(nb_frames_str)
    elif fps > 0 and (video_duration or duration) > 0:
        num_frames = int(round(fps * (video_duration or duration)))
    else:
        num_frames = 0

    filesize = local_path.stat().st_size if local_path is not None and local_path.exists() else 0
    raw_size = width * height * 3 * num_frames  # assume 8-bit RGB
    compression_ratio = (raw_size / filesize) if filesize > 0 else 0.0

    return {
        "path": path,
        "width": width,
        "height": height,
        "fps": fps,
        "duration": duration,
        "video_duration": video_duration,
        "codec": codec,
        "codec_tag": codec_tag,
        "bitrate": bitrate,
        "filesize": filesize,
        "num_frames": num_frames,
        "raw_size": raw_size,
        "compression_ratio": compression_ratio,
    }


def print_video_info(path: str) -> None:
    """Pretty-print video (or image) information."""

    # simple extension-based image detection to support images as well
    _, ext = os.path.splitext(path)
    ext = ext.lower()
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".exr"}

    is_image = ext in image_exts

    def _fmt_duration(seconds: float) -> str:
        if seconds <= 0:
            return "Unknown"
        m, s = divmod(int(round(seconds)), 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d} ({seconds:.2f} s)"

    def _fmt_bytes(n: int) -> str:
        if n <= 0:
            return "0 B"
        units = ["B", "KB", "MB", "GB", "TB"]
        idx = int(math.floor(math.log(n, 1024)))
        idx = max(0, min(idx, len(units) - 1))
        value = n / (1024 ** idx)
        if idx == 0:
            return f"{int(value)} {units[idx]}"
        return f"{value:.2f} {units[idx]}"

    console = Console()
    table = Table(title=f"{'Image' if is_image else 'Video'} Info: {path}")
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="magenta")

    if is_image:
        # image info: resolution, format, file size, compression, channels
        filesize = os.path.getsize(path) if os.path.exists(path) else 0
        fmt = ext.lstrip(".").upper() or "UNKNOWN"

        try:
            from kiui.utils import read_image

            img = read_image(path, mode="unchanged", order="RGBA")
            if img.ndim == 2:
                h, w = img.shape
                c = 1
            else:
                h, w, c = img.shape
            dtype_str = str(img.dtype)
            itemsize = int(getattr(img.dtype, "itemsize", 1))
        except ImportError:
            # Minimal-install fallback using ffprobe
            probe = get_video_info(path)
            w, h = probe["width"], probe["height"]
            c = None
            dtype_str = probe.get("codec") or "unknown"
            itemsize = 1

        raw_size = int(w * h * (c or 3) * itemsize)
        compression_ratio = (raw_size / filesize) if filesize > 0 else 0.0

        table.add_row("Type", "Image")
        table.add_row("Resolution", f"{w} x {h}")
        if c is not None:
            table.add_row("Channels", str(c))
        table.add_row("DType", dtype_str)
        table.add_row("Format", fmt)
        table.add_row("File size", _fmt_bytes(filesize))
        if compression_ratio > 0:
            table.add_row("Compression", f"{compression_ratio:.2f}x (raw / encoded)")
        else:
            table.add_row("Compression", "Unknown")
    else:
        info = get_video_info(path)

        codec = info["codec"]
        codec_tag = info.get("codec_tag", None) or "unknown"
        codec_hint = {
            "h264": "libx264 / h264_nvenc",
            "hevc": "libx265 / hevc_nvenc",
            "mpeg4": "mpeg4",
        }.get(codec, None)

        table.add_row("Type", "Video")
        table.add_row("Resolution", f"{info['width']} x {info['height']}")
        table.add_row("FPS", f"{info['fps']:.3f}")
        table.add_row("Duration", _fmt_duration(info['duration']))
        table.add_row("Frames", str(info['num_frames']))
        if codec_hint is not None:
            table.add_row("Codec", f"{codec} (encoders: {codec_hint})")
        else:
            table.add_row("Codec", codec)
        table.add_row("Codec tag", codec_tag)
        table.add_row("Bitrate", f"{info['bitrate']} bps")
        table.add_row("File size", _fmt_bytes(info.get("filesize", 0)))

        cr = info.get("compression_ratio", 0.0)
        if cr > 0:
            table.add_row("Compression", f"{cr:.2f}x (raw / encoded)")
        else:
            table.add_row("Compression", "Unknown")

    console.print(table)


def _infer_encoder(src_codec: str, codec: Optional[str]) -> str:
    """Infer a reasonable encoder name from source codec if codec is None."""
    if codec is not None:
        return codec

    if src_codec == "h264":
        return "libx264"
    if src_codec in ["hevc", "h265"]:
        return "libx265"
    if src_codec == "mpeg4":
        return "mpeg4"
    return "libx264"


def _encoder_dimension_multiple(encoder: str) -> int:
    """Return the dimension multiple needed by common chroma-subsampled encoders."""
    lower_encoder = encoder.lower()
    chroma_subsampled_encoders = {
        "h264",
        "libx264",
        "h264_nvenc",
        "h265",
        "hevc",
        "libx265",
        "hevc_nvenc",
        "mpeg4",
    }
    return 2 if lower_encoder in chroma_subsampled_encoders else 1


def _nearest_positive_multiple(value: int, multiple: int) -> int:
    """Round *value* to the closest positive multiple of *multiple*."""
    if value <= 0:
        raise ValueError("video width and height must be > 0.")
    if multiple <= 1:
        return value

    lower = (value // multiple) * multiple
    upper = lower + multiple
    if lower <= 0:
        return upper
    if value - lower <= upper - value:
        return lower
    return upper


def _make_size_encoder_compatible(width: int, height: int, encoder: str) -> Tuple[int, int, int]:
    """Adjust a target size to satisfy common encoder chroma subsampling limits."""
    multiple = _encoder_dimension_multiple(encoder)
    return (
        _nearest_positive_multiple(width, multiple),
        _nearest_positive_multiple(height, multiple),
        multiple,
    )


def _apply_encoder_quiet_flags(cmd: list, encoder: str) -> None:
    """Suppress encoder library chatter while keeping real errors visible."""
    lower_encoder = encoder.lower()
    if lower_encoder in ["libx265", "hevc", "h265"]:
        cmd += ["-x265-params", "log-level=error"]


def _run_ffmpeg_quietly(cmd: list) -> None:
    """Run ffmpeg quietly, printing stderr/stdout only if the command fails."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        # Some demuxers log a read failure but report EOF even with -xerror
        # (e.g. a truncated Matroska file). Ignore untagged encoder chatter.
        if any(tag in result.stderr for tag in ("[error]", "[fatal]", "[panic]")):
            raise ValueError(f"ffmpeg reported an error: {result.stderr.strip()}")
        return

    stderr = result.stderr.strip()
    stdout = result.stdout.strip()
    if stderr:
        print(stderr, file=sys.stderr)
    elif stdout:
        print(stdout, file=sys.stderr)

    error = subprocess.CalledProcessError(
        result.returncode,
        cmd,
        output=result.stdout,
        stderr=result.stderr,
    )
    setattr(error, "_kiui_reported", True)
    raise error


def _encode_videos(
    input_path: str, outputs: Sequence[Tuple[Path, list]], overwrite: bool, *, audio: bool = True,
) -> None:
    if not outputs:
        return
    paths = [path for path, _ in outputs]
    input_name, local_path = _video_input(input_path)
    # Encode the same stream whose geometry, frame rate and duration we probed.
    maps = ["-map", "0:v:0"]
    if audio:
        maps += ["-map", "0:a:0?"]
    with _staged_video_outputs(paths, overwrite, local_path) as staged:
        for (path, options), tmp in zip(outputs, staged):
            _run_ffmpeg_quietly([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "level+error", "-xerror",
                "-err_detect", "explode", "-i", input_name, *maps, *options, str(tmp),
            ])
            # Require an actual video packet, not duration/nb_frames metadata
            # (often absent in Matroska, and not proof that a stream has data).
            packet = subprocess.run([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
                "-show_entries", "packet=size", "-of", "csv=p=0", str(tmp),
            ], check=True, capture_output=True, text=True)
            if not packet.stdout.strip():
                raise ValueError(f"no video packets encoded for {path}")


def _exit_subprocess_error(error: subprocess.CalledProcessError) -> None:
    """Exit CLI subprocess failures without a Python traceback."""
    if not getattr(error, "_kiui_reported", False):
        stderr = error.stderr.strip() if error.stderr else ""
        stdout = error.output.strip() if error.output else ""
        if stderr:
            print(stderr, file=sys.stderr)
        elif stdout:
            print(stdout, file=sys.stderr)
    raise SystemExit(error.returncode)


def _apply_codec_tag(cmd: list, encoder: str, src_tag: str) -> None:
    """Preserve container codec tag (sample entry) when reasonable.

    Examples:
        - keep ``hvc1`` vs ``hev1`` for HEVC
        - keep ``avc1`` vs ``avc3`` for H.264
    """
    lower_encoder = encoder.lower()
    tag = (src_tag or "").lower()

    if not tag:
        return

    if lower_encoder in ["libx265", "hevc", "h265"] and tag in ["hvc1", "hev1"]:
        cmd += ["-tag:v", tag]
    elif lower_encoder in ["libx264", "h264"] and tag in ["avc1", "avc3"]:
        cmd += ["-tag:v", tag]


def _apply_rate_control(
    cmd: list,
    *,
    encoder: str,
    crf: Optional[int],
    preset: str,
    src_bitrate: int,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    src_fps: Optional[float],
    dst_fps: Optional[float],
) -> None:
    """Append bitrate / CRF options to ffmpeg command.

    If crf is None and bitrate is known, try to match source bitrate scaled by
    resolution and fps. Otherwise, fall back to CRF-based mode.
    """
    lower_encoder = encoder.lower()

    if crf is None and src_bitrate > 0:
        # Match source bitrate scaled by resolution (and fps if changed)
        scale_ratio = (dst_w * dst_h) / max(1, src_w * src_h)
        if dst_fps is not None and src_fps is not None and src_fps > 0:
            scale_ratio *= dst_fps / src_fps

        target_bitrate = int(src_bitrate * scale_ratio)
        # clamp to a reasonable range
        target_bitrate = max(100_000, min(target_bitrate, src_bitrate * 2))

        kbps = max(1, target_bitrate // 1000)
        cmd += [
            "-b:v",
            f"{kbps}k",
            "-maxrate",
            f"{kbps}k",
            "-bufsize",
            f"{2 * kbps}k",
        ]
        return

    # CRF-based mode (or bitrate unknown)
    if crf is None:
        crf = 18  # sensible default when we cannot infer bitrate

    if lower_encoder == "mpeg4":
        # mpeg4 does not use CRF; use qscale instead (1 best, 31 worst)
        q = max(1, min(31, int(round(crf / 2))))  # map CRF 18 -> q≈9 as a heuristic
        cmd += [
            "-q:v",
            str(q),
        ]
    else:
        cmd += [
            "-crf",
            str(crf),
            "-preset",
            preset,
        ]


def resize_video(
    input_path: str,
    output_path: str,
    width: Optional[int] = None,
    height: Optional[int] = None,
    codec: Optional[str] = None,
    crf: Optional[int] = None,
    preset: str = "medium",
    fps: Optional[float] = None,
    *,
    overwrite: bool = False,
) -> None:
    """Resize a video and save to a new file using ffmpeg.

    Args:
        input_path: Path to the input video.
        output_path: Path to the output video.
        width: Target width. If None, it will be inferred from ``height`` while
            keeping the aspect ratio.
        height: Target height. If None, it will be inferred from ``width`` while
            keeping the aspect ratio.
        codec: Video codec / encoder name for ffmpeg, e.g. ``"h264"``, ``"hevc"``,
            ``"libx264"``, ``"libx265"``, ``"mpeg4"``, ``"h264_nvenc"``, ``"hevc_nvenc"``.
            If None, try to pick a reasonable encoder based on the input codec.
        crf: Constant Rate Factor (quality, lower is better) for CRF-based codecs
            (e.g. libx264 / libx265). If None, the function will try to roughly
            match the source video's bitrate (scaled by resolution/fps) instead
            of using CRF. For ``"mpeg4"``, this is mapped to a quantizer value
            ``q:v`` internally when CRF is provided.
        preset: ffmpeg preset, e.g. ``"slow"``, ``"medium"``, ``"fast"``.
        fps: If not None, resample video to this FPS.
        overwrite: Replace an existing output only after successful validation.

    If the requested size is incompatible with the selected encoder's default
    chroma subsampling, it is rounded to the closest compatible size and a
    warning is printed.
    """

    # inspect source
    info = get_video_info(input_path)
    src_w, src_h = info["width"], info["height"]
    src_fps = info["fps"] if info["fps"] > 0 else None
    src_bitrate = info["bitrate"]
    src_codec = (info["codec"] or "").lower()
    src_tag = (info.get("codec_tag") or "").lower()

    # infer missing spatial dimension to keep aspect ratio
    if width is None and height is None:
        # resolution unchanged, maybe we are changing fps/codec.
        width = src_w
        height = src_h
    
    if width is None:
        # infer width from height
        width = int(round(src_w * (height / src_h)))
    if height is None:
        # infer height from width
        height = int(round(src_h * (width / src_w)))

    # choose codec if not specified
    codec = _infer_encoder(src_codec, codec)

    compatible_width, compatible_height, dimension_multiple = _make_size_encoder_compatible(
        width, height, codec
    )
    if compatible_width != width or compatible_height != height:
        print(
            "Warning: requested output size "
            f"{width}x{height} may be incompatible with {codec}'s chroma subsampling; "
            f"using closest compatible size {compatible_width}x{compatible_height} "
            f"(dimensions must be multiples of {dimension_multiple}).",
            file=sys.stderr,
        )
        width, height = compatible_width, compatible_height

    vf_filters = [f"scale={width}:{height}:flags=lanczos"]
    if fps is not None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("resize_video: fps must be > 0.")
        video_duration = info["video_duration"]
        if (
            src_fps is not None and fps > src_fps and info["num_frames"] > 2
            and video_duration > 0 and min(width, height) >= 32
        ):
            # minterpolate needs lookahead at EOF. Supply cloned frames, then
            # trim to the VIDEO duration (container duration may include longer audio).
            vf_filters.extend([
                "tpad=stop_mode=clone:stop=3",
                f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
                f"trim=duration={video_duration:.9f}",
            ])
        else:
            # No interpolation window or reliable trim boundary: use frame timestamps.
            vf_filters.append(f"fps=fps={fps}:round=near")
    vf_filter = ",".join(vf_filters)

    cmd = [
        "-vf",
        vf_filter,
        "-c:v",
        codec,
    ]

    # preserve container codec tag (sample entry) for better compatibility
    _apply_codec_tag(cmd, codec, src_tag)
    _apply_encoder_quiet_flags(cmd, codec)

    if fps is not None:
        # Force CFR output behavior for widest compatibility across ffmpeg versions.
        cmd += ["-vsync", "cfr"]

    # quality / rate control (bitrate match or CRF)
    _apply_rate_control(
        cmd,
        encoder=codec,
        crf=crf,
        preset=preset,
        src_bitrate=src_bitrate,
        src_w=src_w,
        src_h=src_h,
        dst_w=width,
        dst_h=height,
        src_fps=src_fps,
        dst_fps=fps,
    )

    cmd += ["-c:a", "copy"]
    _encode_videos(input_path, [(Path(output_path), cmd)], overwrite)


def _has_audio(path: str) -> bool:
    """Return True if the optional first audio stream is present."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() != ""


def _plan_preview_geometry(
    *,
    src_w: int,
    src_h: int,
    src_fps: float,
    video_bitrate: float,
    max_long_side: int,
    max_fps: float,
    min_long_side: int,
    min_fps: float,
    target_bpp: float,
) -> Tuple[int, int, float]:
    """Decide preview resolution and fps, downsampling only when needed.

    Resolution is reduced before framerate. The function first caps the long
    side and fps to the requested maxima, then shrinks resolution so the
    available ``video_bitrate`` yields at least ``target_bpp`` bits per pixel;
    only if resolution hits ``min_long_side`` and quality is still starved does
    it drop the framerate toward ``min_fps``.

    Args:
        video_bitrate: Available video bitrate budget in bits per second
            (<= 0 means unknown; geometry is then only capped, not bpp-driven).

    Returns:
        (dst_w, dst_h, dst_fps) before encoder-compatibility rounding.
    """

    src_long = max(src_w, src_h)
    # 1) hard caps: never upscale; clamp long side and fps.
    scale = min(1.0, max_long_side / src_long)
    dst_fps = min(src_fps, max_fps) if src_fps and src_fps > 0 else max_fps

    # 2) quality-driven resolution reduction to hit target bits-per-pixel.
    if video_bitrate > 0 and dst_fps > 0 and target_bpp > 0:
        max_pixels = video_bitrate / (target_bpp * dst_fps)
        cur_pixels = (src_w * scale) * (src_h * scale)
        if cur_pixels > max_pixels:
            scale *= math.sqrt(max_pixels / cur_pixels)

    # clamp resolution to the floor (but never upscale beyond the cap above).
    floor_scale = min(1.0, min_long_side / src_long)
    if src_long * scale < min_long_side:
        scale = floor_scale

    dst_w = max(1, int(round(src_w * scale)))
    dst_h = max(1, int(round(src_h * scale)))

    # 3) framerate reduction only if resolution floor is reached and bpp still low.
    if video_bitrate > 0 and target_bpp > 0:
        fps_for_quality = video_bitrate / (target_bpp * dst_w * dst_h)
        if fps_for_quality < dst_fps:
            dst_fps = max(min_fps, min(dst_fps, fps_for_quality))

    return dst_w, dst_h, dst_fps


def preview_video(
    input_path: str,
    output_path: Optional[str] = None,
    target_mb: float = 10.0,
    codec: str = "libx264",
    crf: int = 23,
    preset: str = "medium",
    max_resolution: int = 1920,
    min_resolution: int = 480,
    max_fps: float = 30.0,
    min_fps: float = 15.0,
    audio_kbps: int = 128,
    target_bpp: float = 0.06,
    verbose: bool = True,
    *,
    overwrite: bool = False,
) -> str:
    """Create a share-friendly preview that stays under a file-size target.

    The preview uses a widely compatible codec (defaults to H.264 / yuv420p in
    an mp4 container with faststart and AAC audio) and is encoded with
    "capped CRF": quality-driven CRF with a ``maxrate`` cap derived from the
    size target, so short/simple clips keep high quality while long/large ones
    stay under the cap. Downsampling is applied only when the input is too large
    for the budget, preferring resolution reduction over framerate reduction.

    Args:
        input_path: Path to the input video.
        output_path: Path to the output video. If None, ``<input>_preview.mp4``
            next to the input is used.
        target_mb: Target maximum file size in MB (mebibytes). Default 10.
        codec: Video encoder. Default ``"libx264"`` for best compatibility.
        crf: Constant Rate Factor (quality; lower is better). Default 23.
        preset: ffmpeg preset, e.g. ``"slow"``, ``"medium"``, ``"fast"``.
        max_resolution: Cap on the longest spatial side (px). Inputs larger than
            this (e.g. 2K/4K) are downscaled. Default 1920.
        min_resolution: Floor on the longest side (px) when downscaling for
            quality. Default 480.
        max_fps: Cap on framerate. Inputs faster than this are resampled down.
        min_fps: Floor on framerate when reducing fps for quality.
        audio_kbps: AAC audio bitrate; also reserved from the size budget. Set 0
            to drop audio. Ignored if the input has no audio.
        target_bpp: Desired bits-per-pixel-per-frame used to decide downsampling.
        verbose: Print a before/after summary.
        overwrite: Replace an existing output only after successful validation.

    Returns:
        The output path.
    """

    input_name, _ = _video_input(input_path)
    if output_path is None:
        base, _ = os.path.splitext(input_name)
        output_path = f"{base}_preview.mp4"

    info = get_video_info(input_path)
    src_w, src_h = info["width"], info["height"]
    src_fps = info["fps"]
    duration = info["duration"]
    src_bitrate = info["bitrate"]

    has_audio = audio_kbps > 0 and _has_audio(input_name)

    # bitrate budget from size target (mebibytes -> bits), reserving overhead + audio.
    target_bytes = target_mb * 1024 * 1024
    overhead = 0.03  # container / muxing slack
    video_bitrate = 0.0
    if duration > 0:
        budget_bits = target_bytes * 8 * (1 - overhead)
        if has_audio:
            budget_bits -= audio_kbps * 1000 * duration
        video_bitrate = max(0.0, budget_bits / duration)

    # decide geometry (resolution first, framerate second).
    dst_w, dst_h, dst_fps = _plan_preview_geometry(
        src_w=src_w,
        src_h=src_h,
        src_fps=src_fps,
        video_bitrate=video_bitrate,
        max_long_side=max_resolution,
        max_fps=max_fps,
        min_long_side=min_resolution,
        min_fps=min_fps,
        target_bpp=target_bpp,
    )

    # make encoder-compatible (even dimensions for chroma subsampling).
    dst_w, dst_h, _ = _make_size_encoder_compatible(dst_w, dst_h, codec)

    fps_changed = src_fps > 0 and abs(dst_fps - src_fps) > 1e-3
    res_changed = dst_w != src_w or dst_h != src_h

    vf_filters = []
    if res_changed:
        vf_filters.append(f"scale={dst_w}:{dst_h}:flags=lanczos")
    if fps_changed:
        vf_filters.append(f"fps=fps={dst_fps:.6g}:round=near")
    # yuv420p for maximal playback compatibility.
    vf_filters.append("format=yuv420p")
    vf_filter = ",".join(vf_filters)

    cmd = [
        "-vf",
        vf_filter,
        "-c:v",
        codec,
        "-crf",
        str(crf),
        "-preset",
        preset,
    ]

    _apply_encoder_quiet_flags(cmd, codec)

    # capped CRF: bound the average bitrate so the file stays under target.
    if video_bitrate > 0:
        kbps = max(100, int(video_bitrate // 1000))
        # no point exceeding source bitrate.
        if src_bitrate > 0:
            kbps = min(kbps, max(100, src_bitrate // 1000))
        cmd += [
            "-maxrate",
            f"{kbps}k",
            "-bufsize",
            f"{2 * kbps}k",
        ]

    if fps_changed:
        cmd += ["-vsync", "cfr"]

    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", f"{audio_kbps}k"]

    # faststart enables progressive playback / streaming before full download.
    cmd += ["-movflags", "+faststart"]
    _encode_videos(input_path, [(Path(output_path), cmd)], overwrite, audio=has_audio)

    out_size = os.path.getsize(output_path) if os.path.exists(output_path) else 0

    if verbose:
        def _mb(n: int) -> str:
            return f"{n / (1024 * 1024):.2f} MB"

        console = Console()
        table = Table(title=f"Preview: {input_path} -> {output_path}")
        table.add_column("Field", style="cyan", no_wrap=True)
        table.add_column("Source", style="yellow")
        table.add_column("Preview", style="green")
        table.add_row("Resolution", f"{src_w} x {src_h}", f"{dst_w} x {dst_h}")
        table.add_row(
            "FPS",
            f"{src_fps:.3f}" if src_fps > 0 else "Unknown",
            f"{dst_fps:.3f}",
        )
        table.add_row("Codec", info["codec"], codec)
        table.add_row("File size", _mb(info.get("filesize", 0)), _mb(out_size))
        table.add_row("Target", "", f"<= {target_mb:.1f} MB")
        console.print(table)

        if out_size > target_bytes:
            print(
                f"Warning: preview ({_mb(out_size)}) still exceeds the target "
                f"({target_mb:.1f} MB). Try a lower --crf-ceiling resolution, "
                f"a smaller --max-resolution, or a lower --max-fps.",
                file=sys.stderr,
            )

    return output_path


def split_video(
    input_path: str,
    output_dir: str,
    timestamps: Sequence[float],
    codec: Optional[str] = None,
    crf: Optional[int] = None,
    preset: str = "medium",
    uniform: Optional[float] = None,
    drop_last: bool = False,
    *,
    overwrite: bool = False,
) -> None:
    """Split a long video into shorter clips given split timestamps.

    Args:
        input_path: Path to the input video.
        output_dir: Directory to save the clips.
        timestamps: Absolute cut times in seconds, or successive segment lengths
            when ``drop_last=True``. Pass an empty sequence for uniform splits.
        codec: Video codec / encoder name for ffmpeg, e.g. ``"h264"``, ``"hevc"``,
            ``"libx264"``, ``"libx265"``, ``"mpeg4"``, ``"h264_nvenc"``, ``"hevc_nvenc"``.
            If None, try to pick a reasonable encoder based on the input codec.
        crf: Constant Rate Factor (quality, lower is better). If None, the
            function will try to roughly match the source video's bitrate.
        preset: ffmpeg preset, e.g. ``"slow"``, ``"medium"``, ``"fast"``.
        uniform: If not None, split the video into uniform segments of this many
            seconds. If ``drop_last=True``, any remaining tail shorter than this
            interval is dropped. If ``drop_last=False``, a final shorter segment
            is kept. Cannot be used together with explicit ``timestamps``.
        drop_last: Drop any remaining part of the video that is not explicitly
            covered by timestamps or a full uniform interval.
        overwrite: Replace existing clips only after validating all encodes.
    """

    info = get_video_info(input_path)
    duration = info["video_duration"] or info["duration"]
    src_w, src_h = info["width"], info["height"]
    src_fps = info["fps"] if info["fps"] > 0 else None
    src_bitrate = info["bitrate"]
    src_codec = (info["codec"] or "").lower()
    src_tag = (info.get("codec_tag") or "").lower()

    # choose codec if not specified
    codec = _infer_encoder(src_codec, codec)

    if uniform is not None and timestamps:
        raise ValueError("split_video: specify either timestamps or uniform, not both.")

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("split_video: a known positive duration is required.")
    if uniform is not None:
        if not math.isfinite(uniform) or uniform <= 0:
            raise ValueError("split_video: uniform interval must be finite and > 0.")
        # Compute from the index, not repeated floating-point addition (e.g. 0.1).
        intervals = duration / uniform
        nearest = round(intervals)
        if math.isclose(intervals, nearest, rel_tol=0, abs_tol=1e-9) and nearest > 0:
            boundaries = [i * uniform for i in range(nearest)] + [duration]
        else:
            boundaries = [i * uniform for i in range(math.floor(intervals) + 1)]
            if not drop_last:
                boundaries.append(duration)
    else:
        # timestamps-based splitting
        ts = [float(t) for t in timestamps if float(t) > 0.0]
        if drop_last:
            # interpret timestamps as segment lengths
            boundaries = [0.0]
            acc = 0.0
            for seg_len in ts:
                acc += seg_len
                if acc >= duration:
                    boundaries.append(duration)
                    break
                boundaries.append(acc)
        else:
            # interpret timestamps as absolute boundaries within (0, duration)
            ts = sorted({t for t in ts if t < duration})
            boundaries = [0.0] + ts
            if boundaries[-1] != duration:
                boundaries.append(duration)

    input_name, _ = _video_input(input_path)
    base = os.path.splitext(os.path.basename(input_name))[0]

    outputs = []
    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        seg_len = max(0.0, end - start)
        seg_seconds = int(round(seg_len))

        out_path = os.path.join(output_dir, f"{base}_{i:03d}_{seg_seconds}.mp4")

        cmd = [
            "-ss",
            f"{start:.6f}",
            "-to",
            f"{end:.6f}",
            "-c:v",
            codec,
        ]

        # preserve container codec tag (sample entry) for better compatibility
        _apply_codec_tag(cmd, codec, src_tag)

        # quality / rate control (bitrate match or CRF, resolution unchanged)
        _apply_rate_control(
            cmd,
            encoder=codec,
            crf=crf,
            preset=preset,
            src_bitrate=src_bitrate,
            src_w=src_w,
            src_h=src_h,
            dst_w=src_w,
            dst_h=src_h,
            src_fps=src_fps,
            dst_fps=src_fps,
        )

        cmd += ["-c:a", "copy"]
        outputs.append((Path(out_path), cmd))

    _encode_videos(input_path, outputs, overwrite)


def main(argv: Optional[Sequence[str]] = None, prog: str = "kivi"):
    import argparse

    parser = argparse.ArgumentParser(prog=prog, description="Simple video tools based on ffmpeg.")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # info
    parser_info = subparsers.add_parser("info", help="Inspect video information.")
    parser_info.add_argument("path", type=str, help="Path to input video.")

    # resize
    parser_resize = subparsers.add_parser("resize", help="Resize a video and save to output.")
    parser_resize.add_argument("input", type=str, help="Path to input video.")
    parser_resize.add_argument("output", type=str, help="Path to output video.")
    parser_resize.add_argument(
        "--width",
        type=int,
        default=None,
        help="Target width. If omitted, inferred from height to keep aspect ratio.",
    )
    parser_resize.add_argument(
        "--height",
        type=int,
        default=None,
        help="Target height. If omitted, inferred from width to keep aspect ratio.",
    )
    parser_resize.add_argument(
        "--codec",
        type=str,
        default=None,
        choices=["h264", "hevc", "libx264", "libx265", "mpeg4", "h264_nvenc", "hevc_nvenc"],
        help="ffmpeg video codec / encoder name. If omitted, try to infer from the input.",
    )
    parser_resize.add_argument(
        "--crf",
        type=int,
        default=None,
        help="ffmpeg CRF (quality; lower is higher-quality). If omitted, try to roughly match the input bitrate.",
    )
    parser_resize.add_argument("--preset", type=str, default="medium", help="ffmpeg preset.")
    parser_resize.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Target FPS. If provided, ffmpeg will resample the frames to this FPS.",
    )

    # preview
    parser_preview = subparsers.add_parser(
        "preview",
        help="Create a share-friendly preview under a file-size target.",
    )
    parser_preview.add_argument("input", type=str, help="Path to input video.")
    parser_preview.add_argument(
        "output",
        type=str,
        nargs="?",
        default=None,
        help="Path to output video. Default: <input>_preview.mp4.",
    )
    parser_preview.add_argument(
        "--target-mb",
        type=float,
        default=10.0,
        help="Target maximum file size in MB. Default 10.",
    )
    parser_preview.add_argument(
        "--codec",
        type=str,
        default="libx264",
        choices=["libx264", "libx265", "h264_nvenc", "hevc_nvenc"],
        help="Video encoder. Default libx264 (most compatible).",
    )
    parser_preview.add_argument(
        "--crf",
        type=int,
        default=23,
        help="CRF quality ceiling (lower is higher-quality). Default 23.",
    )
    parser_preview.add_argument("--preset", type=str, default="medium", help="ffmpeg preset.")
    parser_preview.add_argument(
        "--max-resolution",
        type=int,
        default=1920,
        help="Cap on the longest side (px). Larger inputs are downscaled. Default 1920.",
    )
    parser_preview.add_argument(
        "--min-resolution",
        type=int,
        default=480,
        help="Floor on the longest side (px) when downscaling. Default 480.",
    )
    parser_preview.add_argument(
        "--max-fps",
        type=float,
        default=30.0,
        help="Cap on framerate. Faster inputs are resampled down. Default 30.",
    )
    parser_preview.add_argument(
        "--min-fps",
        type=float,
        default=15.0,
        help="Floor on framerate when reducing fps for quality. Default 15.",
    )
    parser_preview.add_argument(
        "--audio-kbps",
        type=int,
        default=128,
        help="AAC audio bitrate (kbps). 0 to drop audio. Default 128.",
    )

    # split
    parser_split = subparsers.add_parser("split", help="Split a video into clips.")
    parser_split.add_argument("input", type=str, help="Path to input video.")
    parser_split.add_argument("output_dir", type=str, help="Directory to save clips.")
    parser_split.add_argument(
        "--timestamps",
        type=float,
        nargs="*",
        default=None,
        help="Optional split timestamps in seconds, e.g. --timestamps 10 20 30.",
    )
    parser_split.add_argument(
        "--uniform",
        type=float,
        default=None,
        help="Uniform segment length in seconds, e.g. --uniform 10.",
    )
    parser_split.add_argument(
        "--drop_last",
        action="store_true",
        help="Drop any remaining tail not covered by timestamps or full uniform intervals.",
    )
    parser_split.add_argument(
        "--codec",
        type=str,
        default=None,
        choices=["h264", "hevc", "libx264", "libx265", "mpeg4", "h264_nvenc", "hevc_nvenc"],
        help="ffmpeg video codec / encoder name. If omitted, try to infer from the input.",
    )
    parser_split.add_argument(
        "--crf",
        type=int,
        default=None,
        help="ffmpeg CRF (quality; lower is higher-quality). If omitted, try to roughly match the input bitrate.",
    )
    parser_split.add_argument("--preset", type=str, default="medium", help="ffmpeg preset.")

    for subparser in (parser_resize, parser_preview, parser_split):
        subparser.add_argument(
            "--overwrite", action="store_true",
            help="Replace existing outputs after successful encoding and validation.",
        )

    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.cmd == "info":
            print_video_info(args.path)
        elif args.cmd == "resize":
            resize_video(
                input_path=args.input,
                output_path=args.output,
                width=args.width,
                height=args.height,
                codec=args.codec,
                crf=args.crf,
                preset=args.preset,
                overwrite=args.overwrite,
                fps=args.fps,
            )
        elif args.cmd == "preview":
            preview_video(
                input_path=args.input,
                output_path=args.output,
                target_mb=args.target_mb,
                codec=args.codec,
                crf=args.crf,
                preset=args.preset,
                overwrite=args.overwrite,
                max_resolution=args.max_resolution,
                min_resolution=args.min_resolution,
                max_fps=args.max_fps,
                min_fps=args.min_fps,
                audio_kbps=args.audio_kbps,
            )
        elif args.cmd == "split":
            # basic validation for CLI: require either timestamps or uniform
            if (not args.timestamps or len(args.timestamps) == 0) and args.uniform is None:
                raise ValueError("split: please provide either --timestamps or --uniform.")
            if args.uniform is not None and args.timestamps and len(args.timestamps) > 0:
                raise ValueError("split: please provide only one of --timestamps or --uniform, not both.")

            split_video(
                input_path=args.input,
                output_dir=args.output_dir,
                timestamps=args.timestamps or [],
                codec=args.codec,
                crf=args.crf,
                preset=args.preset,
                overwrite=args.overwrite,
                uniform=args.uniform,
                drop_last=args.drop_last,
            )
    except subprocess.CalledProcessError as error:
        _exit_subprocess_error(error)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{prog}: {error}\n")


if __name__ == "__main__":
    main()
