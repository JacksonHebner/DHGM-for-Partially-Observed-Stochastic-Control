"""Restore the gitignored results_rl/<run> symlinks into RL scratch storage.

Creates missing links; with --relink also repoints existing symlinks
that target another directory (never replaces files or directories, never
touches scratch).  Usage: python3 dhgm_rl_links.py [--results-dir DIR]
[--scratch DIR] [--relink] (default scratch $DHGM_RL_SCRATCH or
/scratch/hebner/rework_rl, the October 2026 campaign's RL storage).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


DEFAULT_SCRATCH = os.environ.get("DHGM_RL_SCRATCH", "/scratch/hebner/rework_rl")
# Run directories <sacb|rppo>_<bench>_a<i>_s<seed> (suffixed tag families
# such as sacb10_* match too).
RUN_GLOBS = (
    "rppo*_*",
    "sacb*_*",
)


def _resolved_link_target(link: Path) -> Path:
    target = Path(os.readlink(link))
    if not target.is_absolute():
        target = link.parent / target
    return target.resolve(strict=False)


def restore_links(results_dir: Path, scratch: Path,
                  relink: bool = False) -> tuple[int, int, int]:
    """Create missing run links and return (created, existing, conflicts);
    relink=True repoints symlinks that target another directory (counted
    as created)."""
    if not scratch.is_dir():
        print(f"[rl-links] scratch unavailable: {scratch}; nothing to restore")
        return 0, 0, 0

    results_dir.mkdir(parents=True, exist_ok=True)
    created = existing = conflicts = 0
    seen: set[str] = set()

    for pattern in RUN_GLOBS:
        for target in sorted(scratch.glob(pattern)):
            if target.name in seen or not target.is_dir():
                continue
            seen.add(target.name)
            target = target.resolve()
            link = results_dir / target.name

            if link.is_symlink():
                if _resolved_link_target(link) == target:
                    existing += 1
                elif relink:
                    link.unlink()
                    link.symlink_to(target, target_is_directory=True)
                    print(f"[rl-links] repointed {link} -> {target}")
                    created += 1
                else:
                    print(f"[rl-links] conflict: {link} points elsewhere")
                    conflicts += 1
                continue

            if link.exists():
                print(f"[rl-links] conflict: {link} exists and is not a symlink")
                conflicts += 1
                continue

            link.symlink_to(target, target_is_directory=True)
            created += 1

    print(
        f"[rl-links] {created} created, {existing} already correct, "
        f"{conflicts} conflict(s)"
    )
    return created, existing, conflicts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Restore ignored results_rl links to scratch checkpoints."
    )
    parser.add_argument("--results-dir", default="results_rl")
    parser.add_argument(
        "--scratch",
        default=os.environ.get("DHGM_RL_SCRATCH", DEFAULT_SCRATCH),
    )
    parser.add_argument("--relink", action="store_true",
                        help="repoint symlinks that target another "
                             "directory")
    args = parser.parse_args()

    _, _, conflicts = restore_links(
        Path(args.results_dir), Path(args.scratch).expanduser(),
        relink=args.relink)
    return 1 if conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
