#!/usr/bin/env python3
"""
Download videos from the DanceVerse R2 bucket that are not already local.
"""

import argparse
import sys
from pathlib import Path

from botocore.exceptions import ClientError, EndpointConnectionError
from tqdm import tqdm

from r2_utils import BUCKET, PREFIX, get_client, handle_r2_error, human_size, is_video_key, list_objects


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "videos"


def local_path_for_key(key, output_dir):
    """Map videos/foo.mp4 to <output_dir>/foo.mp4."""
    rel = key[len(PREFIX):] if key.startswith(PREFIX) else key
    return output_dir / rel


def download_video(client, obj, output_dir):
    """Download one R2 object to output_dir with a progress bar."""
    key = obj["Key"]
    local_path = local_path_for_key(key, output_dir)

    if local_path.exists():
        print(f"  -  Skipped (already local): {local_path}")
        return "skipped"

    local_path.parent.mkdir(parents=True, exist_ok=True)
    size = obj.get("Size", 0)

    with tqdm(
        total=size,
        unit="B",
        unit_scale=True,
        desc=f"  > {local_path.name}",
        leave=False,
    ) as bar:
        client.download_file(
            Bucket=BUCKET,
            Key=key,
            Filename=str(local_path),
            Callback=lambda b: bar.update(b),
        )

    print(f"  +  Downloaded: {local_path} ({human_size(size)})")
    return "downloaded"


def main():
    parser = argparse.ArgumentParser(
        description="Download missing videos from DanceVerse R2 into data/videos/."
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Local output directory (default: ../data/videos from this folder).",
    )
    args = parser.parse_args()

    output_dir = Path(args.output).expanduser().resolve()
    client = get_client()

    try:
        objects = list_objects(client, prefix=PREFIX)
    except (ClientError, EndpointConnectionError) as e:
        handle_r2_error(e, action="list bucket contents")

    videos = [obj for obj in objects if is_video_key(obj["Key"])]
    if not videos:
        print(f"No videos found at s3://{BUCKET}/{PREFIX}")
        return

    print(f"Found {len(videos)} video(s) at s3://{BUCKET}/{PREFIX}")
    print(f"Syncing missing files to {output_dir}")

    downloaded = 0
    skipped = 0
    failed = []

    for obj in videos:
        try:
            status = download_video(client, obj, output_dir)
        except (ClientError, EndpointConnectionError) as e:
            key = obj["Key"]
            code = e.response["Error"]["Code"] if isinstance(e, ClientError) else type(e).__name__
            print(f"  x  Failed: {key} — {code}")
            failed.append(key)
            continue

        if status == "downloaded":
            downloaded += 1
        elif status == "skipped":
            skipped += 1

    print(f"\nDone. {downloaded} downloaded, {skipped} skipped, {len(failed)} failed.")
    if failed:
        print("Failed files:")
        for key in failed:
            print(f"  - {key}")
        sys.exit(1)


if __name__ == "__main__":
    main()
