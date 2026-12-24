from __future__ import annotations

import importlib
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Optional, Sequence

COMMANDS: dict[str, tuple[str, str, str]] = {
    # command: (module, alias, description)
    "sys": ("kiui.sys", "kiss", "System, GPU, and PyTorch/CUDA environment info"),
    "slurm": ("kiui.slurm", "ks", "Slurm cluster queue, history, logs, cancel, usage"),
    "video": ("kiui.video", "kivi", "Video/image info, resize, preview, and split"),
    "dot": ("kiui.dot", "kidot", "One-command Linux dotfiles and ~/bin CLI tools setup"),
    "render": ("kiui.render", "kire", "3D mesh viewer and offline multi-view/video renderer"),
}


def _get_version() -> str:
    try:
        return version("kiui")
    except PackageNotFoundError:
        return "unknown"


def _print_help() -> None:
    lines = [
        "usage: kiui <command> [args...]",
        "",
        "kiui personal toolkit CLI",
        "",
        "commands:",
    ]
    for cmd, (_, alias, desc) in COMMANDS.items():
        lines.append(f"  {cmd:<8} ({alias:<5})  {desc}")
    lines.extend(
        [
            "",
            "options:",
            "  -h, --help     Show this help message and exit",
            "  -V, --version  Show kiui version and exit",
            "",
            "Run `kiui <command> --help` (or `<alias> --help`) for command-specific help.",
        ]
    )
    print("\n".join(lines))


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)

    if not args or args[0] in ("-h", "--help"):
        _print_help()
        return

    if args[0] in ("-V", "--version"):
        print(f"kiui {_get_version()}")
        return

    cmd, rest = args[0], args[1:]
    if cmd not in COMMANDS:
        print(f"kiui: unknown command '{cmd}'\n", file=sys.stderr)
        _print_help()
        sys.exit(2)

    module_name, _, _ = COMMANDS[cmd]
    module = importlib.import_module(module_name)
    module.main(rest, prog=f"kiui {cmd}")


if __name__ == "__main__":
    main()
