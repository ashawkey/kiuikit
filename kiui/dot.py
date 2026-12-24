"""One-command personal Linux dotfiles and ~/bin CLI tool setup (`kidot`)."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()

ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "dotfiles"
BASHRC_LOADER = 'if [ -r "$HOME/.bashrc.kiui" ]; then . "$HOME/.bashrc.kiui"; fi'
USER_AGENT = "kiui-kidot"
HTTP_TIMEOUT = 60

# Expected Vundle bundle directories for kiui/assets/dotfiles/vimrc
VIM_BUNDLES = (
    "Vundle.vim",
    "molokai",
    "vim-colors-solarized",
    "nerdtree",
    "supertab",
    "vim-oscyank",
)


@dataclass(frozen=True)
class StepResult:
    category: str  # "dotfile" | "tool"
    name: str
    status: str  # "installed" | "updated" | "skipped" | "failed"
    detail: str = ""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    binary: str
    description: str
    source: str  # "github" | "gitlab"
    repo: str
    asset_name: Callable[[str, str], str]
    version_args: tuple[str, ...] = ("--version",)
    archive: str = "tar.gz"  # "tar.gz" | "zip" | "raw"
    extra_binaries: tuple[str, ...] = ()


def _strip_v(tag: str) -> str:
    return tag[1:] if tag.startswith("v") else tag


def _musl_arch(arch: str) -> str:
    return "x86_64" if arch == "amd64" else "aarch64"


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="s5cmd",
        binary="s5cmd",
        description="Fast parallel S3 and local filesystem execution tool",
        source="github",
        repo="peak/s5cmd",
        asset_name=lambda tag, arch: f"s5cmd_{_strip_v(tag)}_Linux-{'64bit' if arch == 'amd64' else 'arm64'}.tar.gz",
        version_args=("version",),
    ),
    ToolSpec(
        name="rg",
        binary="rg",
        description="ripgrep fast recursive text search",
        source="github",
        repo="BurntSushi/ripgrep",
        asset_name=lambda tag, arch: f"ripgrep-{tag}-{_musl_arch(arch)}-unknown-linux-musl.tar.gz",
    ),
    ToolSpec(
        name="just",
        binary="just",
        description="Command runner",
        source="github",
        repo="casey/just",
        asset_name=lambda tag, arch: f"just-{tag}-{_musl_arch(arch)}-unknown-linux-musl.tar.gz",
    ),
    ToolSpec(
        name="gh",
        binary="gh",
        description="GitHub CLI",
        source="github",
        repo="cli/cli",
        asset_name=lambda tag, arch: f"gh_{_strip_v(tag)}_linux_{arch}.tar.gz",
    ),
    ToolSpec(
        name="glab",
        binary="glab",
        description="GitLab CLI",
        source="gitlab",
        repo="gitlab-org/cli",
        asset_name=lambda tag, arch: f"glab_{_strip_v(tag)}_linux_{arch}.tar.gz",
    ),
    ToolSpec(
        name="fd",
        binary="fd",
        description="Simple, fast alternative to find",
        source="github",
        repo="sharkdp/fd",
        asset_name=lambda tag, arch: f"fd-{tag}-{_musl_arch(arch)}-unknown-linux-musl.tar.gz",
    ),
    ToolSpec(
        name="fzf",
        binary="fzf",
        description="Command-line fuzzy finder",
        source="github",
        repo="junegunn/fzf",
        asset_name=lambda tag, arch: f"fzf-{_strip_v(tag)}-linux_{arch}.tar.gz",
    ),
    ToolSpec(
        name="jq",
        binary="jq",
        description="Command-line JSON processor",
        source="github",
        repo="jqlang/jq",
        asset_name=lambda tag, arch: f"jq-linux-{arch}",
        archive="raw",
    ),
    ToolSpec(
        name="bat",
        binary="bat",
        description="cat clone with syntax highlighting",
        source="github",
        repo="sharkdp/bat",
        asset_name=lambda tag, arch: f"bat-{tag}-{_musl_arch(arch)}-unknown-linux-musl.tar.gz",
    ),
    ToolSpec(
        name="uv",
        binary="uv",
        description="Fast Python package and project manager",
        source="github",
        repo="astral-sh/uv",
        asset_name=lambda tag, arch: f"uv-{_musl_arch(arch)}-unknown-linux-musl.tar.gz",
        extra_binaries=("uvx",),
    ),
    ToolSpec(
        name="rclone",
        binary="rclone",
        description="Cloud storage sync and transfer tool",
        source="github",
        repo="rclone/rclone",
        asset_name=lambda tag, arch: f"rclone-{tag}-linux-{arch}.zip",
        version_args=("version",),
        archive="zip",
    ),
    ToolSpec(
        name="dust",
        binary="dust",
        description="Intuitive disk usage analyzer (du alternative)",
        source="github",
        repo="bootandy/dust",
        asset_name=lambda tag, arch: f"dust-{tag}-{_musl_arch(arch)}-unknown-linux-musl.tar.gz",
    ),
    ToolSpec(
        name="yq",
        binary="yq",
        description="Command-line YAML/JSON/TOML processor",
        source="github",
        repo="mikefarah/yq",
        asset_name=lambda tag, arch: f"yq_linux_{arch}",
        archive="raw",
    ),
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _detect_linux_arch() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "amd64"
    if machine in ("aarch64", "arm64"):
        return "arm64"
    raise RuntimeError(f"Unsupported CPU architecture: {machine}")


def _run_cmd(
    cmd: Sequence[str],
    *,
    timeout: float = 30.0,
    env: Optional[dict[str, str]] = None,
) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except FileNotFoundError:
        return 127, "", "not found"
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"


def _http_headers(host: str) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if host == "github":
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
    elif host == "gitlab":
        token = os.environ.get("GITLAB_TOKEN")
        if token:
            headers["PRIVATE-TOKEN"] = token
    return headers


def _resolve_github_latest_tag(repo: str) -> str:
    """Resolve latest GitHub release tag via 302 redirect (avoids REST API rate limits)."""
    url = f"https://github.com/{repo}/releases/latest"
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, headers=_http_headers("github"))
    try:
        with opener.open(req, timeout=HTTP_TIMEOUT) as resp:
            final_url = resp.geturl()
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            final_url = e.headers.get("Location", "")
        else:
            raise RuntimeError(f"GitHub HTTP {e.code} resolving latest release for {repo}") from e

    marker = "/releases/tag/"
    if marker not in final_url:
        raise RuntimeError(f"Unexpected redirect URL for {repo}: {final_url}")
    return final_url.split(marker, 1)[1].strip("/")


def _resolve_gitlab_latest(repo: str) -> tuple[str, dict[str, str]]:
    """Resolve latest GitLab release tag and asset link map."""
    encoded = repo.replace("/", "%2F")
    url = f"https://gitlab.com/api/v4/projects/{encoded}/releases/permalink/latest"
    req = urllib.request.Request(url, headers=_http_headers("gitlab"))
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    tag = data["tag_name"]
    links = {
        link["name"]: link.get("direct_asset_url") or link["url"]
        for link in data.get("assets", {}).get("links", [])
        if "name" in link and (link.get("direct_asset_url") or link.get("url"))
    }
    return tag, links


def _download_file(url: str, dest: Path, host: str) -> None:
    req = urllib.request.Request(url, headers=_http_headers(host))
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)


def _extract_binaries(
    archive_path: Path,
    archive_type: str,
    names: Sequence[str],
    extract_dir: Path,
) -> dict[str, Path]:
    wanted = set(names)
    found: dict[str, Path] = {}

    if archive_type == "raw":
        found[names[0]] = archive_path
        return found

    extract_dir.mkdir(parents=True, exist_ok=True)

    if archive_type == "tar.gz":
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if base in wanted and base not in found:
                    out_path = extract_dir / base
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    found[base] = out_path
    elif archive_type == "zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base = Path(info.filename).name
                if base in wanted and base not in found:
                    out_path = extract_dir / base
                    with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    found[base] = out_path
    else:
        raise ValueError(f"Unsupported archive type: {archive_type}")

    missing = [n for n in names if n not in found]
    if missing:
        raise RuntimeError(f"Archive did not contain expected binary: {', '.join(missing)}")
    return found


def _install_executable(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.tmp.", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            shutil.copyfileobj(inp, out)
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _binary_version(binary_path: Path, version_args: Sequence[str]) -> Optional[str]:
    rc, out, err = _run_cmd([str(binary_path), *version_args], timeout=10.0)
    if rc != 0:
        return None
    text = out or err
    if not text:
        return "ok"
    return text.splitlines()[0].strip()


class _BackupManager:
    def __init__(self, home: Path) -> None:
        self.home = home
        self.backup_dir: Optional[Path] = None

    def backup(self, target: Path) -> Path:
        if self.backup_dir is None:
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            self.backup_dir = Path(
                tempfile.mkdtemp(prefix=f".kiui-backup-{stamp}-", dir=self.home)
            )
            os.chmod(self.backup_dir, 0o700)
        dest = self.backup_dir / target.name
        shutil.move(str(target), str(dest))
        return dest


def _install_managed_file(
    target: Path,
    content: bytes,
    backups: _BackupManager,
) -> str:
    """Install a managed regular file into HOME atomically.

    Returns "skipped", "installed", or "updated".
    """
    is_symlink = target.is_symlink()
    exists = target.exists()

    if exists and not is_symlink and not target.is_file():
        raise RuntimeError(f"Refusing to replace non-file: {target}")

    if exists and not is_symlink and target.read_bytes() == content:
        return "skipped"

    existed_before = is_symlink or exists
    if existed_before:
        backups.backup(target)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return "updated" if existed_before else "installed"


def _setup_bash(home: Path, backups: _BackupManager) -> StepResult:
    try:
        managed_src = (ASSETS_DIR / "bashrc").read_bytes()
        status_managed = _install_managed_file(home / ".bashrc.kiui", managed_src, backups)

        bashrc_path = home / ".bashrc"
        if bashrc_path.exists() and not bashrc_path.is_symlink() and not bashrc_path.is_file():
            raise RuntimeError(f"Refusing to modify non-file: {bashrc_path}")

        existing_text = ""
        if bashrc_path.exists() and bashrc_path.is_file():
            existing_text = bashrc_path.read_text(encoding="utf-8", errors="surrogateescape")

        loader_lines = existing_text.splitlines()
        if BASHRC_LOADER in loader_lines:
            status_loader = "skipped"
        else:
            sep = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
            prefix = f"{existing_text}{sep}\n" if existing_text else ""
            new_text = f"{prefix}{BASHRC_LOADER}\n"
            status_loader = _install_managed_file(
                bashrc_path,
                new_text.encode("utf-8", errors="surrogateescape"),
                backups,
            )

        if status_managed == "skipped" and status_loader == "skipped":
            return StepResult("dotfile", "bash", "skipped", "~/.bashrc.kiui already up to date")
        overall = "installed" if "installed" in (status_managed, status_loader) else "updated"
        return StepResult("dotfile", "bash", overall, "~/.bashrc.kiui + ~/.bashrc loader")
    except Exception as e:
        return StepResult("dotfile", "bash", "failed", str(e))


def _vim_plugins_present(home: Path) -> bool:
    bundle_root = home / ".vim" / "bundle"
    vundle_file = bundle_root / "Vundle.vim" / "autoload" / "vundle.vim"
    if not vundle_file.is_file():
        return False
    for name in VIM_BUNDLES:
        p = bundle_root / name
        if not p.is_dir() or not any(p.iterdir()):
            return False
    return True


def _setup_vim(home: Path, backups: _BackupManager, *, skip_plugins: bool) -> StepResult:
    try:
        vimrc_bytes = (ASSETS_DIR / "vimrc").read_bytes()
        vimrc_target = home / ".vimrc"

        if skip_plugins:
            status = _install_managed_file(vimrc_target, vimrc_bytes, backups)
            detail = "~/.vimrc (--no-vim-plugins)"
            return StepResult("dotfile", "vim", status, detail)

        plugins_ok = _vim_plugins_present(home)
        if not plugins_ok:
            for req_cmd in ("git", "vim"):
                if shutil.which(req_cmd) is None:
                    raise RuntimeError(f"Required command not found: {req_cmd}")

            vundle_dir = home / ".vim" / "bundle" / "Vundle.vim"
            env = os.environ.copy()
            env["HOME"] = str(home)
            env["GIT_TERMINAL_PROMPT"] = "0"

            if not (vundle_dir / "autoload" / "vundle.vim").is_file():
                if vundle_dir.exists() or vundle_dir.is_symlink():
                    raise RuntimeError(f"Incomplete Vundle install: {vundle_dir}")
                vundle_dir.parent.mkdir(parents=True, exist_ok=True)
                rc, _, err = _run_cmd(
                    [
                        "git",
                        "clone",
                        "--depth",
                        "1",
                        "https://github.com/VundleVim/Vundle.vim.git",
                        str(vundle_dir),
                    ],
                    timeout=120.0,
                    env=env,
                )
                if rc != 0:
                    raise RuntimeError(f"git clone Vundle failed: {err or f'exit {rc}'}")

            with tempfile.TemporaryDirectory(prefix="kidot-vim-") as tmp_dir:
                tmp_vimrc = Path(tmp_dir) / ".vimrc"
                tmp_log = Path(tmp_dir) / "vim.log"
                tmp_vimrc.write_bytes(vimrc_bytes)
                installer_vim = ASSETS_DIR / "install-vim-plugins.vim"
                rc, _, err = _run_cmd(
                    [
                        "vim",
                        "-N",
                        "-es",
                        "-i",
                        "NONE",
                        "-n",
                        "-u",
                        str(tmp_vimrc),
                        f"-V1{tmp_log}",
                        "-S",
                        str(installer_vim),
                    ],
                    timeout=300.0,
                    env=env,
                )
                if rc != 0:
                    log_tail = ""
                    if tmp_log.is_file():
                        lines = tmp_log.read_text(encoding="utf-8", errors="replace").splitlines()
                        log_tail = " | ".join(lines[-3:])
                    raise RuntimeError(f"Vim plugin install failed: {log_tail or err or f'exit {rc}'}")

        status = _install_managed_file(vimrc_target, vimrc_bytes, backups)
        if status == "skipped" and plugins_ok:
            return StepResult("dotfile", "vim", "skipped", "~/.vimrc + Vundle plugins ready")
        overall = "installed" if (status == "installed" or not plugins_ok) else "updated"
        detail = "~/.vimrc + Vundle plugins"
        return StepResult("dotfile", "vim", overall, detail)
    except Exception as e:
        return StepResult("dotfile", "vim", "failed", str(e))


def _check_tmux_prereqs() -> Optional[str]:
    if shutil.which("tmux") is None:
        return "tmux not found"
    rc, out, _ = _run_cmd(["tmux", "-V"], timeout=5.0)
    m = re.match(r"^tmux\s+(\d+)\.(\d+)", out)
    if rc != 0 or not m:
        return f"could not parse tmux version ({out or f'exit {rc}'})"
    major, minor = int(m.group(1)), int(m.group(2))
    if (major, minor) < (2, 6):
        return f"tmux >= 2.6 required (found {out})"

    if shutil.which("perl") is None:
        return "perl not found (required by oh-my-tmux)"
    rc, _, _ = _run_cmd(["perl", "-MTime::HiRes", "-e", "1"], timeout=5.0)
    if rc != 0:
        return "Perl Time::HiRes missing (required by oh-my-tmux)"

    for cmd in ("awk", "sed"):
        if shutil.which(cmd) is None:
            return f"{cmd} not found (required by oh-my-tmux)"
    return None


def _setup_tmux(home: Path, backups: _BackupManager) -> StepResult:
    try:
        err = _check_tmux_prereqs()
        if err:
            return StepResult("dotfile", "tmux", "failed", err)

        s1 = _install_managed_file(home / ".tmux.conf", (ASSETS_DIR / "tmux.conf").read_bytes(), backups)
        s2 = _install_managed_file(
            home / ".tmux.conf.local", (ASSETS_DIR / "tmux.conf.local").read_bytes(), backups
        )
        if s1 == "skipped" and s2 == "skipped":
            return StepResult("dotfile", "tmux", "skipped", "~/.tmux.conf(.local) already up to date")
        overall = "installed" if "installed" in (s1, s2) else "updated"
        return StepResult("dotfile", "tmux", overall, "~/.tmux.conf + ~/.tmux.conf.local")
    except Exception as e:
        return StepResult("dotfile", "tmux", "failed", str(e))


def _is_executable(path: Path) -> bool:
    try:
        st = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and bool(st.st_mode & 0o111)


def _setup_tool(spec: ToolSpec, bin_dir: Path, arch: str, *, upgrade: bool) -> StepResult:
    target = bin_dir / spec.binary
    all_bins = (spec.binary, *spec.extra_binaries)
    already_present = all(_is_executable(bin_dir / b) for b in all_bins)

    if already_present and not upgrade:
        ver = _binary_version(target, spec.version_args)
        if ver is not None:
            return StepResult("tool", spec.name, "skipped", ver)

    try:
        if spec.source == "github":
            tag = _resolve_github_latest_tag(spec.repo)
            asset = spec.asset_name(tag, arch)
            url = f"https://github.com/{spec.repo}/releases/download/{tag}/{asset}"
        elif spec.source == "gitlab":
            tag, links = _resolve_gitlab_latest(spec.repo)
            asset = spec.asset_name(tag, arch)
            url = links.get(asset) or (
                f"https://gitlab.com/{spec.repo}/-/releases/{tag}/downloads/{asset}"
            )
        else:
            raise ValueError(f"Unknown source: {spec.source}")

        with tempfile.TemporaryDirectory(prefix=f"kidot-{spec.name}-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            dl_path = tmp_path / asset
            _download_file(url, dl_path, spec.source)
            extracted = _extract_binaries(dl_path, spec.archive, all_bins, tmp_path / "extract")
            for bname, bpath in extracted.items():
                _install_executable(bpath, bin_dir / bname)

        ver = _binary_version(target, spec.version_args)
        if ver is None:
            raise RuntimeError(f"Installed binary failed smoke check: {target}")

        status = "updated" if already_present else "installed"
        return StepResult("tool", spec.name, status, f"{tag} ({ver})")
    except Exception as e:
        return StepResult("tool", spec.name, "failed", str(e))


STATUS_STYLES = {
    "installed": "bold green",
    "updated": "bold yellow",
    "skipped": "dim",
    "failed": "bold red",
}


def _print_step(res: StepResult) -> None:
    st = STATUS_STYLES.get(res.status, "white")
    console.print(
        f"  [{st}]\\[{res.status}][/{st}] {escape(res.name)}: {escape(res.detail)}",
        highlight=False,
    )


def _print_summary(results: Sequence[StepResult], bin_dir: Path, backup_dir: Optional[Path]) -> None:
    table = Table(title="kidot summary", box=box.SIMPLE_HEAVY, show_lines=False)
    table.add_column("Type", style="dim", no_wrap=True)
    table.add_column("Item", style="bold cyan", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Detail")

    for r in results:
        st = STATUS_STYLES.get(r.status, "white")
        table.add_row(r.category, r.name, f"[{st}]{r.status}[/{st}]", escape(r.detail))

    console.print()
    console.print(table)

    if backup_dir is not None:
        console.print(f"[yellow]Backups saved in:[/yellow] {backup_dir}")

    failed = [r for r in results if r.status == "failed"]
    if failed:
        console.print(
            f"[bold red]{len(failed)} item(s) failed.[/bold red] "
            "Re-run [bold]kidot[/bold] to retry; already installed items will be skipped."
        )
    else:
        console.print(
            f"[bold green]All done.[/bold green] "
            f"Run [bold]source ~/.bashrc[/bold] (or open a new shell) to load dotfiles and [bold]{bin_dir}[/bold]."
        )


def run_setup(
    *,
    home: Optional[Path] = None,
    bin_dir: Optional[Path] = None,
    upgrade: bool = False,
    skip_vim_plugins: bool = False,
    skip_tools: bool = False,
    skip_dotfiles: bool = False,
) -> int:
    if sys.platform != "linux":
        console.print(f"[bold red]kidot currently supports Linux only (detected: {sys.platform}).[/bold red]")
        return 1

    home_dir = (home or Path.home()).resolve()
    target_bin = (bin_dir or (home_dir / "bin")).resolve()
    backups = _BackupManager(home_dir)
    results: list[StepResult] = []

    if not skip_dotfiles:
        console.print("[bold]Setting up dotfiles (bash, vim, tmux)...[/bold]")
        for fn in (
            lambda: _setup_bash(home_dir, backups),
            lambda: _setup_vim(home_dir, backups, skip_plugins=skip_vim_plugins),
            lambda: _setup_tmux(home_dir, backups),
        ):
            res = fn()
            results.append(res)
            _print_step(res)

    if not skip_tools:
        arch = _detect_linux_arch()
        target_bin.mkdir(parents=True, exist_ok=True)
        console.print(f"[bold]Setting up CLI tools in {target_bin} (linux/{arch})...[/bold]")
        for spec in TOOLS:
            res = _setup_tool(spec, target_bin, arch, upgrade=upgrade)
            results.append(res)
            _print_step(res)

    _print_summary(results, target_bin, backups.backup_dir)
    return 1 if any(r.status == "failed" for r in results) else 0


def main(argv: Optional[Sequence[str]] = None, prog: str = "kidot") -> None:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="One-command setup for Linux dotfiles (bash, vim, tmux) and ~/bin CLI tools.",
    )
    parser.add_argument(
        "--upgrade",
        action="store_true",
        help="Re-download and update CLI tools already present in ~/bin.",
    )
    parser.add_argument(
        "--no-vim-plugins",
        action="store_true",
        help="Install ~/.vimrc without cloning/installing Vundle plugins.",
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help="Only configure dotfiles; skip installing ~/bin CLI tools.",
    )
    parser.add_argument(
        "--no-dotfiles",
        action="store_true",
        help="Only install ~/bin CLI tools; skip configuring dotfiles.",
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=None,
        help="Target directory for CLI binaries (default: ~/bin).",
    )
    args = parser.parse_args(argv)

    rc = run_setup(
        bin_dir=args.bin_dir,
        upgrade=args.upgrade,
        skip_vim_plugins=args.no_vim_plugins,
        skip_tools=args.no_tools,
        skip_dotfiles=args.no_dotfiles,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
