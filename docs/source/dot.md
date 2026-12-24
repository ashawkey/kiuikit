# Dotfiles & CLI Tools Setup (`kidot`)

[[source]](https://github.com/ashawkey/kiuikit/blob/main/kiui/dot.py)

`kidot` provides one-command Linux machine setup for personal dotfiles and standalone CLI tools in `~/bin`. It is idempotent: if any step fails (for example due to network issues), re-running `kidot` automatically skips items that are already installed.

## Usage

```bash
# one-command full setup (dotfiles + ~/bin CLI tools)
kiui dot   # or short alias: kidot
kidot

# update CLI tools already installed in ~/bin
kidot --upgrade

# install ~/.vimrc without cloning Vundle plugins (e.g. offline node)
kidot --no-vim-plugins

# optional: only dotfiles or only tools
kidot --no-tools
kidot --no-dotfiles
```

After setup, run `source ~/.bashrc` (or open a new shell) to load `~/.bashrc.kiui` and prepend `~/bin` to `PATH`.

## What gets installed

### Dotfiles (Linux)
- **Bash**: writes `~/.bashrc.kiui` and appends a guarded loader line to `~/.bashrc` (prepends `~/bin` to `PATH`).
- **Vim**: writes `~/.vimrc` and bootstraps Vundle plugins (`molokai`, `vim-colors-solarized`, `nerdtree`, `supertab`, `vim-oscyank`).
- **tmux**: writes `~/.tmux.conf` and `~/.tmux.conf.local` (oh-my-tmux; requires `tmux >= 2.6`, `perl` with `Time::HiRes`, `awk`, `sed`).

Replaced files or symlinks are backed up to `~/.kiui-backup-YYYYMMDD-HHMMSS-*`.

### CLI Tools (`~/bin`, `x86_64` & `arm64`)
Installed as standalone prebuilt binaries without root privileges:

`s5cmd`, `rg` (ripgrep), `just`, `gh`, `glab`, `fd`, `fzf`, `jq`, `bat`, `uv` (+ `uvx`), `rclone`, `dust`, `yq`.
