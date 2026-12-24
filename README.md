<p align="center">
    <picture>
    <img alt="kiuikit_logo" src="docs/source/_static/logo.png" width="10%">
    </picture>
    </br>
    <b>Kiuikit</b>
    </br>
    <code>pip install kiui</code>
    &nbsp;&nbsp;&bull;&nbsp;&nbsp;
    <a href="https://kit.kiui.moe/">Documentation</a>
</p>

A personal toolkit for system, Slurm, video, dotfiles, and 3D vision utilities.

### Install

```bash
# minimal package (all lightweight CLI tools + core Python utilities)
pip install kiui

# with optional CV/3D dependencies (torch, opencv, trimesh, dearpygui, ...)
pip install "kiui[full]"

# latest from git
pip install git+https://github.com/ashawkey/kiuikit.git
```

### CLI Tools

All CLI tools are available under the unified `kiui <command>` entry point, as well as short aliases:

| Unified CLI | Alias | Description |
|-------------|-------|-------------|
| `kiui sys` | `kiss` | System information — OS, CPU, memory, storage, GPU, PyTorch/CUDA/Triton |
| `kiui slurm` | `ks` | Slurm job management — info, job, queue, history, log, cancel, pending, usage |
| `kiui video` | `kivi` | Video/image info, resize, preview (capped-CRF), split |
| `kiui dot` | `kidot` | One-command Linux dotfiles (bash, vim, tmux) and `~/bin` CLI tools setup |
| `kiui render` | `kire` | GUI 3D mesh viewer & offline renderer with PBR, auto-rotate, save video |

Run `kiui --help` to list all commands, or `kiui <command> --help` (e.g. `kiui video --help` / `kivi --help`). Video transcodes require system `ffmpeg` and `ffprobe`; they refuse to overwrite existing outputs unless you pass `--overwrite`.

### Python Library

| Module | Highlights |
|--------|-----------|
| `kiui.utils` (re-exported on `kiui`) | `lo()` / `log()` inspection, `seed_everything`, JSON/pickle/image I/O, `batch_process_files` |
| `kiui.video` | `read_video` / `write_video`, `get_video_info`, `resize_video`, `preview_video`, `split_video` |
| `kiui.timer` | `sync_timer` context manager & decorator (CUDA-synchronized when active, wall-clock fallback) |
| `kiui.op` | Vector & image helpers (`dot`, `length`, `safe_normalize`, `uv_padding`, `recenter`) for torch & numpy |
| `kiui.cam` | `OrbitCamera`, projection / unprojection & camera pose utilities |
| `kiui.mesh` | Torch-native `Mesh` — load `.obj/.glb/.ply/.fbx`, export, auto-UV, auto-normalize |

See the [documentation](https://kit.kiui.moe/) for full API and CLI details.
