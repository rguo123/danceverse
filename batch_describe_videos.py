"""Run `describe_video.py` on every video in `data/videos/` that does not already have a matching JSON file in `data/descriptions/`.

Usage:
    python batch_describe_videos.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov"}


def find_video_files(video_root: Path) -> list[Path]:
    """
    Recursively collect all supported video files under data/videos/.
    """
    video_files = []

    for path in video_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
            video_files.append(path)

    return sorted(video_files)


def main():
    # Build project-relative paths from this script's location so the script
    # works even if it is launched from a different current directory.
    project_root = Path(__file__).resolve().parent
    video_root = project_root / "data" / "videos"
    descriptions_root = project_root / "data" / "descriptions"

    # Make sure the descriptions folder exists before we start checking files.
    descriptions_root.mkdir(parents=True, exist_ok=True)

    if not video_root.exists():
        raise FileNotFoundError(f"Video folder not found: {video_root}")

    video_files = find_video_files(video_root)

    if not video_files:
        print("No .mp4 or .mov videos were found in data/videos/.")
        return

    success_count = 0
    failure_count = 0
    skipped_count = 0

    for video_path in video_files:
        # Each video maps to one JSON file using the video's stem name.
        json_path = descriptions_root / f"{video_path.stem}.json"

        if json_path.exists():
            print(f"SKIP: {video_path} -> {json_path.name} already exists")
            skipped_count += 1
            continue

        print(f"PROCESS: {video_path}")

        try:
            # Call the existing describe_video.py script using the current
            # Python interpreter so we stay inside the same environment.
            result = subprocess.run(
                [sys.executable, "describe_video.py", str(video_path)],
                cwd=project_root,
                check=True,
            )

            if result.returncode == 0:
                print(f"SUCCESS: {video_path}")
                success_count += 1

        except subprocess.CalledProcessError as error:
            # If one video fails, report it and keep going with the rest.
            print(f"FAIL: {video_path}")
            print(f"Reason: describe_video.py exited with code {error.returncode}")
            failure_count += 1
        except Exception as error:
            # Catch any unexpected Python-side errors so the batch still continues.
            print(f"FAIL: {video_path}")
            print(f"Reason: {error}")
            failure_count += 1

    print("\nBatch complete.")
    print(f"Skipped: {skipped_count}")
    print(f"Processed successfully: {success_count}")
    print(f"Failed: {failure_count}")


if __name__ == "__main__":
    main()
