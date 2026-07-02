"""Build DanceVerse upload metadata sidecars and a CSV manifest."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
METADATA_FIELDS = [
    "filename",
    "stem",
    "relative_path_from_video_root",
    "parent_folder",
    "original_local_filepath",
    "file_extension",
    "file_size_bytes",
    "r2_video_key",
    "r2_metadata_key",
    "metadata_created_at",
]


def find_video_files(video_root: Path) -> list[Path]:
    """Return supported video files under video_root in deterministic order."""
    return sorted(
        path
        for path in video_root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def build_video_metadata(video_path: Path, video_root: Path, created_at: str) -> dict:
    """Create the objective metadata record for one video file."""
    relative_path = video_path.relative_to(video_root)

    return {
        "filename": video_path.name,
        "stem": video_path.stem,
        "relative_path_from_video_root": str(relative_path),
        "parent_folder": video_path.parent.name,
        "original_local_filepath": str(video_path.resolve()),
        "file_extension": video_path.suffix.lower(),
        "file_size_bytes": video_path.stat().st_size,
        "r2_video_key": f"videos/{video_path.name}",
        "r2_metadata_key": f"videos/{video_path.stem}.json",
        "metadata_created_at": created_at,
    }


def sidecar_path_for_video(video_path: Path) -> Path:
    """Return the uploader-compatible <video_stem>.json sidecar path."""
    return video_path.with_suffix(".json")


def write_sidecar_json(path: Path, metadata: dict) -> None:
    """Write one pretty-printed JSON metadata sidecar."""
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def write_manifest(path: Path, rows: list[dict]) -> None:
    """Write the CSV upload manifest for easy inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=METADATA_FIELDS)
    df.to_csv(path, index=False)


def build_metadata(
    video_root: Path,
    manifest_path: Path,
    overwrite: bool = False,
    dry_run: bool = False,
) -> tuple[pd.DataFrame, int, int]:
    """
    Build sidecar JSON metadata files and a CSV manifest.

    Returns the manifest DataFrame, number of JSON files created, and number skipped.
    """
    video_root = Path(video_root).resolve()
    manifest_path = Path(manifest_path).resolve()

    if not video_root.exists():
        raise FileNotFoundError(f"Video root not found: {video_root}")

    created_at = datetime.now(timezone.utc).isoformat()
    videos = find_video_files(video_root)
    rows: list[dict] = []
    created_count = 0
    skipped_count = 0

    for video_path in videos:
        metadata = build_video_metadata(video_path, video_root, created_at)
        rows.append(metadata)

        sidecar_path = sidecar_path_for_video(video_path)
        if sidecar_path.exists() and not overwrite:
            skipped_count += 1
            continue

        created_count += 1
        if not dry_run:
            write_sidecar_json(sidecar_path, metadata)

    df = pd.DataFrame(rows, columns=METADATA_FIELDS)

    if not dry_run:
        write_manifest(manifest_path, rows)

    print_summary(
        videos_found=len(videos),
        json_created=created_count,
        json_skipped=skipped_count,
        manifest_path=manifest_path,
        dry_run=dry_run,
    )

    return df, created_count, skipped_count


def print_summary(
    videos_found: int,
    json_created: int,
    json_skipped: int,
    manifest_path: Path,
    dry_run: bool,
) -> None:
    """Print a compact run summary."""
    action = "Would create" if dry_run else "Created"
    manifest_action = "Would write" if dry_run else "Wrote"

    print("DanceVerse metadata build")
    print(f"Videos found: {videos_found}")
    print(f"JSON files {action.lower()}: {json_created}")
    print(f"JSON files skipped because metadata already existed: {json_skipped}")
    print(f"{manifest_action} manifest: {manifest_path}")


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Create uploader-compatible sidecar JSON metadata for videos."
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        default=Path("data/raw_videos"),
        help="Directory to recursively scan for videos.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/upload_manifest.csv"),
        help="CSV manifest path to write.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing <video_stem>.json sidecar files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would happen without writing JSON or CSV files.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the metadata builder from the command line."""
    args = parse_args()
    build_metadata(
        video_root=args.video_root,
        manifest_path=args.manifest,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
