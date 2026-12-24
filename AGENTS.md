# AGENTS.md — Kiuikit (`kiui`)

## Project

Kiuikit is a personal toolkit of system/Slurm/video/dotfiles CLI tools and lightweight Python/3D vision utilities, published as `kiui`.

- Python **>=3.10**; setuptools build (`pyproject.toml` is authoritative).
- Install: `pip install -e .`; all optional CV/3D dependencies: `pip install -e ".[full]"`.
- CLI entry points are declared in `pyproject.toml`: unified `kiui <command>` (`kiui/__main__.py`) plus short aliases (`kiss`, `ks`, `kivi`, `kidot`, `kire`).
- Keep minimal installs importable and runnable for all lightweight tools (`kiui`, `kiss`, `ks`, `kivi`, `kidot`, `kiui.utils`, `kiui.timer`). Do not import heavy optional dependencies (`torch`, `numpy`, `cv2`, `PIL`, `nvdiffrast`, etc.) at module import time when not required by the module's minimal path.

## Repository map

- `kiui/__init__.py`: lazy submodule loader + public function exports from `kiui/utils.py`.
- `kiui/__main__.py`: unified `kiui <command>` CLI dispatcher.
- `kiui/sys.py`, `kiui/slurm.py`, `kiui/video.py`, `kiui/dot.py`, `kiui/render.py`: CLI tools (each exposes `main(argv=None, prog=...)`).
- `kiui/utils.py`, `kiui/config.py`, `kiui/timer.py`: core Python utilities.
- `kiui/op.py`, `kiui/cam.py`, `kiui/mesh.py`: 3D/CV utilities used by `kiui.render` and library callers.
- `kiui/assets/`: bundled dotfiles (`dotfiles/`) and PBR render assets (`lights/`).
- `docs/source/`: Sphinx documentation.

Inspect the relevant module rather than relying on this high-level map.

## Important contracts

### Root package

`kiui/__init__.py` uses `lazy_loader` to expose modules and public functions parsed from `kiui/utils.py`.

- New public functions in `utils.py` automatically become `kiui.<name>`; do not manually re-export them.
- Preserve lazy imports and the minimal-install path.
- Importing `kiui` loads `kiui.conf` from `./.kiui.yaml`, then `~/.kiui.yaml`.

### CLI

- Every CLI tool is registered in `kiui/__main__.py` (`COMMANDS`) and accepts `main(argv=None, prog=...)`.

## Verification

Run the smallest relevant check:

- Package/import change: `python -c "import kiui"`
- CLI check: `python -m kiui --help` and `python -m kiui <subcmd> --help`
- Build/metadata change: `python -m build`
- Docs: `pip install -r docs/requirements.txt`, then `sphinx-build docs/source docs/build -b dirhtml`

Use focused smoke tests for the changed module and optional dependency; do not install `.[full]` for unrelated checks.

Update `README.md` or `docs/source/` for user-facing behavior. Never commit local `.kiui.yaml`, caches, `node_modules`, build output, or credentials.
