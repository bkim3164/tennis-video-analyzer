"""THETIS downloader built on git partial clone + sparse checkout.

The dataset's 1,980 RGB clips (~3.7 GB) live as regular blobs in a GitHub
repo, which makes git itself the best download client: a **blobless clone**
(``--filter=blob:none``) fetches only the ~8k-entry tree in seconds, and
**sparse checkout** then materializes just the class subdirectories we train
on (v1 uses 4 of 12 classes ≈ 660 clips ≈ 1.2 GB). Compared to scraping raw
file URLs this is resumable, integrity-checked by git, immune to API rate
limits, and expanding to more classes later is one more sparse pattern.

Usage (from the repo root)::

    python -m tennis_analyzer.data.download                # v1 classes
    python -m tennis_analyzer.data.download --all-classes  # everything

The checkout lands in ``data/thetis/`` (gitignored).
"""

import argparse
import subprocess
import sys
from pathlib import Path

from tennis_analyzer.data.thetis import (
    CLASS_TO_SUBDIR,
    RGB_DIR,
    THETIS_REPO_URL,
    V1_CLASSES,
    StrokeClass,
    iter_rgb_clips,
)

#: Default checkout location, relative to the caller's working directory.
DEFAULT_DEST: str = "data/thetis"


class DownloadError(RuntimeError):
    """Raised when a git step of the download fails."""


def _git(args: list[str], cwd: Path | None = None) -> str:
    """Run a git command, returning stdout.

    Args:
        args: Arguments after ``git``.
        cwd: Working directory for the command.

    Returns:
        Captured stdout, stripped.

    Raises:
        DownloadError: If git exits non-zero, with stderr in the message.
    """
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise DownloadError(f"git {args[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def download_thetis(
    dest: Path | str = DEFAULT_DEST,
    classes: tuple[StrokeClass, ...] = V1_CLASSES,
    repo_url: str = THETIS_REPO_URL,
) -> list[Path]:
    """Fetch the RGB clips for the requested classes into ``dest``.

    Idempotent and incremental: a fresh call does a blobless clone; a repeat
    call on an existing checkout only widens the sparse patterns and fetches
    whatever blobs are still missing, so an interrupted download resumes
    where it stopped.

    Args:
        dest: Checkout directory (created if needed).
        classes: Stroke classes to materialize.
        repo_url: Dataset repository (overridable for tests/mirrors).

    Returns:
        Paths of the class directories now present on disk.

    Raises:
        DownloadError: If any git operation fails (e.g., no network).
    """
    dest = Path(dest)
    patterns = [f"{RGB_DIR}/{CLASS_TO_SUBDIR[c]}" for c in classes]

    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Blobless + no-checkout: grabs refs and trees only, no video data yet.
        _git(
            [
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--depth",
                "1",
                repo_url,
                str(dest),
            ]
        )
        _git(["sparse-checkout", "init", "--cone"], cwd=dest)

    # 'set' replaces the pattern list wholesale, so include everything wanted;
    # git downloads blobs only for paths not yet materialized.
    _git(["sparse-checkout", "set", *patterns], cwd=dest)
    _git(["checkout", "HEAD"], cwd=dest)
    return [dest / p for p in patterns]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: download THETIS RGB clips.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Download THETIS RGB clips via git.")
    parser.add_argument("--dest", default=DEFAULT_DEST, help="checkout directory")
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="download all 12 stroke classes instead of the v1 subset",
    )
    args = parser.parse_args(argv)

    classes = tuple(StrokeClass) if args.all_classes else V1_CLASSES
    print(f"Downloading {len(classes)} classes into {args.dest} ...")
    try:
        download_thetis(args.dest, classes)
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    clips = iter_rgb_clips(Path(args.dest), classes)
    print(f"Done: {len(clips)} clips on disk.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
