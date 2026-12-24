# Kiuikit

> We try to keep the code simple and readable, so you are always encouraged to directly read the code!

A personal toolkit for system, Slurm, video, dotfiles, and 3D vision utilities.

## Installation
```bash
# minimal package (lightweight CLI tools + core Python utilities)
pip install kiui

# with optional CV/3D dependencies
pip install "kiui[full]"

# latest from git
pip install -U git+https://github.com/ashawkey/kiuikit.git
```

## CLI Overview

All CLI tools share a unified entry point (`kiui <command>`) and keep convenient short aliases:

| Unified CLI | Alias | Description |
|-------------|-------|-------------|
| `kiui sys` | `kiss` | System, GPU, and PyTorch/CUDA environment info |
| `kiui slurm` | `ks` | Slurm queue, history, logs, cancel, pending, usage |
| `kiui video` | `kivi` | Video/image info, resize, preview, split |
| `kiui dot` | `kidot` | Linux dotfiles and `~/bin` CLI tools setup |
| `kiui render` | `kire` | Interactive 3D mesh viewer and offline renderer |

<!-- toctree -->

.. toctree::
   :caption: Tool
   :hidden:
   :maxdepth: 1
   :titlesonly:

   ./sys.md
   ./slurm.md
   ./video.md
   ./dot.md
   ./render.md

.. toctree::
   :caption: API
   :hidden:
   :maxdepth: 1
   :titlesonly:

   ./utils.md
   ./ops.md
   ./camera.md
   ./mesh.md
   ./misc_api.md
