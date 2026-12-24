# Dotfiles & CLI Tools Setup (`kidot`)

[[source]](https://github.com/ashawkey/kiuikit/blob/main/kiui/dot.py)

`kidot` provides one-command Linux machine setup for personal dotfiles and standalone CLI tools in `~/bin`. You can retry a failed download by re-running `kidot`; working CLI tools are skipped unless you request an upgrade.

## Usage

```bash
# one-command full setup (dotfiles + ~/bin CLI tools)
kiui dot   # or short alias: kidot
kidot

# update CLI tools already installed in ~/bin
kidot --upgrade

# dotfiles only, without downloading tools or cloning Vim plugins
kidot --no-tools --no-vim-plugins

# optional: only dotfiles or only tools
kidot --no-tools
kidot --no-dotfiles
```

After setup, run `source ~/.bashrc` (or open a new shell) to load `~/.bashrc.kiui` and prepend `~/bin` to `PATH`.

## What gets installed

### Dotfiles (Linux)
- **Bash**: stages `~/.bashrc.kiui` and the guarded loader in `~/.bashrc` as one group. If `~/.bashrc` is a symlink to your dotfiles repository, kidot leaves the link and its target alone. Add the exact loader printed by kidot to the repository file, then retry. A linked `.bashrc.kiui` is kept if it already supplies the template independently; otherwise neither file is changed.
- **Vim**: writes `~/.vimrc` and bootstraps Vundle plugins (`molokai`, `vim-colors-solarized`, `nerdtree`, `supertab`, `vim-oscyank`).
- **tmux**: manages `~/.tmux.conf` and creates `~/.tmux.conf.local` only if absent. Existing customizations, including symlinks to readable files, are kept. A dangling link, non-file, or link that passes through `~/.tmux.conf` is rejected before either file is changed. Requires `tmux >= 2.6`, `perl` with `Time::HiRes`, `awk`, and `sed`. Startup and reload never prune TPM or its plugins, even if `.local` fails to load or contains an old automatic-cleanup setting. Use TPM’s explicit cleanup binding when you intend to remove plugins.

Changed dotfiles are staged before replacement. The originals (including symlinks themselves) are copied to the `~/.kiui-backup-YYYYMMDD-HHMMSS-*` directory printed in the summary. To restore one, move that entry back to its original name in your home directory. The tmux files are prepared together: if a replacement fails, earlier replacements in the group are undone.

### CLI Tools (`~/bin`, `x86_64` & `arm64`)
Installed as standalone prebuilt binaries without root privileges:

`s5cmd`, `rg` (ripgrep), `just`, `gh`, `glab`, `fd`, `fzf`, `jq`, `bat`, `uv` (+ `uvx`), `rclone`, `dust`, `yq`.

Release assets are downloaded anonymously over HTTPS, including from release CDNs. Only the initial GitLab API metadata request may use `GITLAB_TOKEN`; redirects never receive it. GitHub release discovery does not use a token.

`uv` and `uvx` are checked and replaced as a pair. If an existing tool set is incomplete or unusable, inspect it and use `--upgrade` to replace it explicitly. Each tool set is smoke-tested in staging and again at its final paths. A failed replacement or check restores previous binaries and removes newly created members. Binary rollback copies are temporary, unlike dotfile backups. If removing a temporary backup directory fails, kidot warns with its path; the cleanup warning does not change the installation or rollback result. These are per-file atomic replacements with rollback on errors, not a crash-atomic transaction across files.
