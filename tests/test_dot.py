"""Offline kidot regression tests; every target lives under pytest's tmp_path."""

import io
import json
import os
import socket
import subprocess
import tarfile
from pathlib import Path
from urllib.request import Request

import pytest

from kiui import dot


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a: pytest.fail("unexpected network access"))


def test_public_download_and_api_headers(monkeypatch, tmp_path):
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "GITLAB_TOKEN"):
        monkeypatch.setenv(name, "test-only")
    requests = []
    asset = "https://cdn.example.invalid/tool"

    def open_request(req):
        requests.append(req)
        if req.full_url == asset:
            return io.BytesIO(b"public")
        return io.BytesIO(json.dumps({"tag_name": "v1", "assets": {"links": [
            {"name": "tool", "url": asset}
        ]}}).encode())

    monkeypatch.setattr(dot, "_open_release", open_request)
    tag, links = dot._resolve_gitlab_latest("group/tool")
    assert tag == "v1"
    dot._download_file(links["tool"], tmp_path / "download")
    api, public = requests
    assert api.full_url == "https://gitlab.com/api/v4/projects/group%2Ftool/releases/permalink/latest"
    assert dict(api.header_items())["Private-token"] == "test-only"
    for url in (asset, "https://gitlab.com/other", "https://gitlab.com:444/api"):
        redirected = dot._HTTPSRedirect().redirect_request(api, None, 302, "", {}, url)
        assert dict(redirected.header_items()) == {"User-agent": dot.USER_AGENT}
    assert dict(public.header_items()) == {"User-agent": dot.USER_AGENT}
    assert (tmp_path / "download").read_bytes() == b"public"


@pytest.mark.parametrize("url", ["http://cdn.example.invalid/x", "file:///tmp/file", "https://u@cdn.example.invalid/x"])
def test_release_urls_require_https_without_userinfo(url, tmp_path):
    with pytest.raises(ValueError, match="HTTPS"):
        dot._download_file(url, tmp_path / "download")
    with pytest.raises(ValueError, match="HTTPS"):
        dot._HTTPSRedirect().redirect_request(Request("https://gitlab.com"), None, 302, "", {}, url)


def test_staging_failure_does_not_move_live_config(tmp_path, monkeypatch):
    target = tmp_path / ".vimrc"
    target.write_bytes(b"original")
    backups = dot._BackupManager(tmp_path)

    def fail_write(self, data):
        assert target.read_bytes() == b"original"
        raise OSError("filesystem full")

    monkeypatch.setattr(Path, "write_bytes", fail_write)
    with pytest.raises(OSError, match="full"):
        dot._install_managed_file(target, b"new", backups)
    assert target.read_bytes() == b"original"
    assert set(tmp_path.iterdir()) == {target}


def test_backup_keeps_live_relative_link_until_replace(tmp_path, monkeypatch):
    target = tmp_path / ".vimrc"
    target.symlink_to("old-vimrc")  # dangling links must be restorable too
    backups = dot._BackupManager(tmp_path)
    replace = os.replace

    def checked_replace(src, dst):
        assert target.readlink() == Path("old-vimrc")
        assert (backups.backup_dir / target.name).readlink() == target.readlink()
        replace(src, dst)

    monkeypatch.setattr(os, "replace", checked_replace)
    assert dot._install_managed_file(target, b"new", backups) == "updated"
    assert target.read_bytes() == b"new"
    assert dot._install_managed_file(target, b"new", backups) == "skipped"


def test_backup_failure_does_not_publish_any_group_member(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"before-a")
    b.write_bytes(b"before-b")
    backup = dot._BackupManager(tmp_path)
    copy = backup.backup

    def fail_second(target):
        if target == b:
            raise OSError("backup failed")
        return copy(target)

    monkeypatch.setattr(backup, "backup", fail_second)
    with pytest.raises(OSError, match="backup failed"):
        dot._install_managed_files({a: b"after-a", b: b"after-b"}, backup)
    assert a.read_bytes() == b"before-a" and b.read_bytes() == b"before-b"


@pytest.mark.parametrize("existing_fragment", [False, True])
def test_bash_second_replace_rolls_back_fragment(tmp_path, monkeypatch, existing_fragment):
    bashrc, fragment = tmp_path / ".bashrc", tmp_path / ".bashrc.kiui"
    bashrc.write_bytes(b"user config")
    if existing_fragment:
        fragment.write_bytes(b"old fragment")
    replace = os.replace

    def fail_loader(src, dst):
        if dst == bashrc:
            assert fragment.read_bytes() == (dot.ASSETS_DIR / "bashrc").read_bytes()
            raise OSError("loader replacement failed")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_loader)
    result = dot._setup_bash(tmp_path, dot._BackupManager(tmp_path))
    assert result.status == "failed" and "loader replacement failed" in result.detail
    assert bashrc.read_bytes() == b"user config"
    if existing_fragment:
        assert fragment.read_bytes() == b"old fragment"
    else:
        assert not fragment.exists()


def test_bash_linked_config_requires_manual_loader_then_can_retry(tmp_path):
    repo = tmp_path / "dotfiles"
    repo.mkdir()
    source = repo / "bashrc"
    source.write_bytes(b"user config\n")
    bashrc = tmp_path / ".bashrc"
    bashrc.symlink_to("dotfiles/bashrc")
    fragment = tmp_path / ".bashrc.kiui"
    backups = dot._BackupManager(tmp_path)

    result = dot._setup_bash(tmp_path, backups)
    assert result.status == "failed" and dot.BASHRC_LOADER in result.detail
    assert source.read_bytes() == b"user config\n"
    assert bashrc.readlink() == Path("dotfiles/bashrc")
    assert not fragment.exists() and backups.backup_dir is None

    source.write_bytes(b"user config\n" + dot.BASHRC_LOADER.encode() + b"\n")
    assert dot._setup_bash(tmp_path, backups).status == "installed"
    assert fragment.read_bytes() == (dot.ASSETS_DIR / "bashrc").read_bytes()
    assert bashrc.readlink() == Path("dotfiles/bashrc") and backups.backup_dir is None
    assert dot._setup_bash(tmp_path, backups).status == "skipped"


def test_bash_linked_fragment_is_not_detached(tmp_path):
    source = tmp_path / "repo-fragment"
    source.write_bytes(b"old fragment")
    fragment = tmp_path / ".bashrc.kiui"
    fragment.symlink_to(source.name)
    bashrc = tmp_path / ".bashrc"
    original = b"# non-UTF8: \xff\r\n# no trailing newline"
    bashrc.write_bytes(original)
    backups = dot._BackupManager(tmp_path)
    result = dot._setup_bash(tmp_path, backups)
    assert result.status == "failed" and dot.BASHRC_LOADER in result.detail
    assert fragment.is_symlink() and source.read_bytes() == b"old fragment"
    assert bashrc.read_bytes() == original and backups.backup_dir is None

    source.write_bytes((dot.ASSETS_DIR / "bashrc").read_bytes())
    assert dot._setup_bash(tmp_path, backups).status == "updated"
    assert fragment.is_symlink()
    assert bashrc.read_bytes() == original + b"\n\n" + dot.BASHRC_LOADER.encode() + b"\n"


@pytest.fixture
def tmux_setup(monkeypatch, tmp_path):
    monkeypatch.setattr(dot, "_check_tmux_prereqs", lambda: None)
    return lambda: dot._setup_tmux(tmp_path, dot._BackupManager(tmp_path))


def test_tmux_preserves_local_customization_and_symlink(tmux_setup, tmp_path):
    assert tmux_setup().status == "installed"
    local = tmp_path / ".tmux.conf.local"
    local.write_bytes(b"set -g mouse on\n")
    assert tmux_setup().status == "skipped"
    local.rename(tmp_path / "custom")
    local.symlink_to("custom")
    (tmp_path / ".tmux.conf").write_text("old main")
    assert tmux_setup().status == "updated"
    assert local.is_symlink() and local.read_bytes() == b"set -g mouse on\n"


def test_tmux_preflight_rejects_invalid_local(tmux_setup, tmp_path):
    main = tmp_path / ".tmux.conf"
    main.write_bytes(b"old")
    local = tmp_path / ".tmux.conf.local"
    local.symlink_to("missing")
    assert tmux_setup().status == "failed"
    assert main.read_bytes() == b"old" and local.is_symlink()


@pytest.mark.parametrize("indirect", [False, True])
def test_tmux_local_cannot_pass_through_main(tmux_setup, tmp_path, indirect):
    main, local = tmp_path / ".tmux.conf", tmp_path / ".tmux.conf.local"
    (tmp_path / "old").write_bytes(b"user config")
    main.symlink_to("old")
    if indirect:
        (tmp_path / "alias").symlink_to(tmp_path)
        (tmp_path / "middle").symlink_to("alias/.tmux.conf")
        local.symlink_to("middle")
    else:
        local.symlink_to(main.name)
    result = tmux_setup()
    assert result.status == "failed" and "resolves through" in result.detail
    assert main.is_symlink() and local.is_symlink() and local.read_bytes() == b"user config"
    assert not list(tmp_path.glob(".kiui-backup-*"))


def test_tmux_independent_links_to_same_referent_are_safe(tmux_setup, tmp_path):
    main, local = tmp_path / ".tmux.conf", tmp_path / ".tmux.conf.local"
    (tmp_path / "shared").write_bytes(b"user config")
    main.symlink_to("shared")
    local.symlink_to("shared")
    assert tmux_setup().status == "updated"
    assert not main.is_symlink() and local.readlink() == Path("shared")
    assert local.read_bytes() == b"user config"


def test_tmux_second_replace_rolls_back_new_local(tmux_setup, monkeypatch, tmp_path):
    main = tmp_path / ".tmux.conf"
    main.write_bytes(b"old")
    local = tmp_path / ".tmux.conf.local"
    replace = os.replace

    def fail_main(src, dest):
        if dest == main:
            assert local.is_file() and main.read_bytes() == b"old"
            raise OSError("cannot publish main")
        replace(src, dest)

    monkeypatch.setattr(os, "replace", fail_main)
    result = tmux_setup()
    assert result.status == "failed" and "cannot publish main" in result.detail
    assert main.read_bytes() == b"old" and not os.path.lexists(local)


@pytest.fixture
def uv_setup(monkeypatch, tmp_path):
    spec = next(t for t in dot.TOOLS if t.name == "uv")
    monkeypatch.setattr(dot, "_resolve_github_latest_tag", lambda _: "v1")

    def download(url, path):
        with tarfile.open(path, "w:gz") as archive:
            for name in ("uv", "uvx"):
                data = f"#!/bin/sh\necho test-{name}\n".encode()
                entry = tarfile.TarInfo("bundle/" + name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))

    monkeypatch.setattr(dot, "_download_file", download)
    return lambda upgrade: dot._setup_tool(spec, tmp_path, "amd64", upgrade=upgrade)


def test_uv_install_skip_and_upgrade(uv_setup, tmp_path):
    assert uv_setup(False).status == "installed"
    assert uv_setup(False).status == "skipped"
    assert uv_setup(True).status == "updated"
    assert {p.name for p in tmp_path.iterdir()} == {"uv", "uvx"}
    (tmp_path / "uvx").unlink()
    result = uv_setup(False)
    assert result.status == "failed" and "--upgrade" in result.detail
    assert not (tmp_path / "uvx").exists()


@pytest.mark.parametrize("failure", ["staging", "second-replace", "installed-check"])
@pytest.mark.parametrize("existing_uvx", [False, True])
def test_uv_failures_preserve_old_set(uv_setup, tmp_path, monkeypatch, failure, existing_uvx):
    uv, uvx = tmp_path / "uv", tmp_path / "uvx"
    uv.symlink_to("original")
    (tmp_path / "original").write_bytes(b"old uv")
    if existing_uvx:
        uvx.write_bytes(b"old uvx")
    version, replace = dot._binary_version, os.replace

    def check(path, args):
        if path.name == "uvx":
            if path.parent != tmp_path and failure == "staging":
                assert uv.is_symlink()
                return None
            if path.parent == tmp_path and failure == "installed-check":
                assert not uv.is_symlink()
                return None
        return version(path, args)

    def publish(src, dest):
        if dest == uvx and failure == "second-replace":
            raise OSError("cannot publish uvx")
        replace(src, dest)

    monkeypatch.setattr(dot, "_binary_version", check)
    monkeypatch.setattr(os, "replace", publish)
    result = uv_setup(True)
    assert result.status == "failed"
    assert "uvx" in result.detail
    assert uv.readlink() == Path("original") and uv.read_bytes() == b"old uv"
    if existing_uvx:
        assert uvx.read_bytes() == b"old uvx"
    else:
        assert not os.path.lexists(uvx)
    assert not list(tmp_path.glob(".*"))


@pytest.mark.parametrize("verify_fails", [False, True])
def test_tool_backup_cleanup_warning_preserves_result(uv_setup, tmp_path, monkeypatch, capsys, verify_fails):
    uv = tmp_path / "uv"
    uv.write_bytes(b"old uv")
    rmtree = dot.shutil.rmtree

    def fail_cleanup(path, *args, **kwargs):
        if Path(path).name.startswith(".kiui-backup-"):
            raise PermissionError("cleanup denied")
        return rmtree(path, *args, **kwargs)

    monkeypatch.setattr(dot.shutil, "rmtree", fail_cleanup)
    if verify_fails:
        version = dot._binary_version

        def fail_final_check(path, args):
            if path == uv:
                raise OSError("original verification failure")
            return version(path, args)

        monkeypatch.setattr(dot, "_binary_version", fail_final_check)
    result = uv_setup(True)
    backup, = tmp_path.glob(".kiui-backup-*")
    warning = capsys.readouterr().err
    assert "Warning" in warning and str(backup) in warning and "cleanup denied" in warning
    if verify_fails:
        assert result.status == "failed" and result.detail == "original verification failure"
        assert uv.read_bytes() == b"old uv" and not (tmp_path / "uvx").exists()
    else:
        assert result.status == "updated" and (backup / "uv").read_bytes() == b"old uv"
        assert uv.read_bytes() != b"old uv" and (tmp_path / "uvx").exists()


def test_tmux_empty_plugin_list_never_removes_existing_plugins(tmp_path):
    # Model a failed source with no @plugin entries and a stale cleanup flag.
    # Use the shipped sh payload and a tmux stub (no server or network).
    config = (dot.ASSETS_DIR / "tmux.conf").read_bytes()
    payload = subprocess.check_output(["cut", "-c3-"], input=config)
    stub = tmp_path / "tmux"
    stub.write_text('#!/bin/sh\ncase "$*" in *-V) echo "tmux 3.2";; esac\n')
    stub.chmod(0o700)
    plugins = tmp_path / "plugins"
    (plugins / "tpm").mkdir(parents=True)
    marker = plugins / "my-plugin"
    marker.write_bytes(b"user data")
    env = dict(PATH=str(tmp_path) + ":" + os.defpath, HOME=str(tmp_path), TMUX="fixture",
               TMUX_PROGRAM=str(stub), TMUX_SOCKET="fixture", tmux_conf_uninstall_plugins_on_reload="true")
    subprocess.run(["sh", "-s", "__apply_plugins", str(plugins), "1", "false", "false", "true"],
                   input=payload, cwd=tmp_path, env=env, capture_output=True, check=True, timeout=5)
    assert marker.read_bytes() == b"user data"
