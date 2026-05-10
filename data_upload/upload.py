#!/usr/bin/env python3
"""
DanceVerse R2 Uploader
======================
Uploads video files (and optional JSON metadata) to the danceverse
Cloudflare R2 bucket under the `videos/` prefix.

Quick start:
    1. pip install -r requirements.txt
    2. Copy .env.example to .env and fill in your R2 credentials
    3. python upload.py path/to/video.mp4

See README.md for full usage and customization.
"""

import argparse
import json
import mimetypes
import os
import sys
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, EndpointConnectionError
from dotenv import load_dotenv
from tqdm import tqdm


# ----- Configuration (edit here to change defaults) -----
BUCKET = "danceverse"
ENDPOINT = "https://d735336e9f60aabc9871e1752beab990.r2.cloudflarestorage.com"
PREFIX = "videos/"  # Folder inside the bucket. Keep the trailing slash.
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
# --------------------------------------------------------


def get_client():
    """Build an S3 client configured for Cloudflare R2."""
    load_dotenv()

    access_key = os.getenv("R2_ACCESS_KEY_ID")
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY")

    if not access_key or not secret_key:
        sys.exit(
            "ERROR: Missing credentials.\n"
            "  Create a .env file in this folder with:\n"
            "      R2_ACCESS_KEY_ID=your_key_here\n"
            "      R2_SECRET_ACCESS_KEY=your_secret_here\n"
            "  See .env.example for the format."
        )

    return boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",  # R2 ignores this but boto3 requires it
        config=Config(signature_version="s3v4"),
    )


def find_sidecar_metadata(video_path: Path):
    """Look for a JSON metadata file next to the video.

    Tries (in order):
      - <video>.json    e.g. dance.mp4.json
      - <stem>.json     e.g. dance.json
    Returns the Path if found, else None.
    """
    candidates = [
        video_path.with_suffix(video_path.suffix + ".json"),
        video_path.with_suffix(".json"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def already_exists(client, key):
    """Check whether an object already exists in the bucket."""
    try:
        client.head_object(Bucket=BUCKET, Key=key)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return False
        raise


def upload_file(client, local_path: Path, key: str, overwrite: bool):
    """Upload one file with a progress bar. Skips if already in bucket
    unless overwrite=True."""
    if not overwrite and already_exists(client, key):
        print(f"  -  Skipped (already in bucket): {key}")
        return

    size = local_path.stat().st_size
    content_type, _ = mimetypes.guess_type(local_path.name)
    extra_args = {"ContentType": content_type} if content_type else {}

    with tqdm(
        total=size,
        unit="B",
        unit_scale=True,
        desc=f"  > {local_path.name}",
        leave=False,
    ) as bar:
        client.upload_file(
            Filename=str(local_path),
            Bucket=BUCKET,
            Key=key,
            ExtraArgs=extra_args,
            Callback=lambda b: bar.update(b),
        )
    print(f"  +  Uploaded: {key}")


def upload_video(client, video_path: Path, explicit_metadata, overwrite: bool):
    """Upload a video and its metadata sidecar (if any).

    Metadata is uploaded as <stem>.json next to the video in the bucket.
    e.g. videos/dance.mp4 + videos/dance.json
    """
    print(f"\nProcessing: {video_path.name}")

    # 1. Upload the video
    video_key = f"{PREFIX}{video_path.name}"
    upload_file(client, video_path, video_key, overwrite=overwrite)

    # 2. Find metadata: explicit arg wins, otherwise look for a sidecar
    metadata_path = explicit_metadata or find_sidecar_metadata(video_path)
    if metadata_path is None:
        return

    # 3. Validate it's actually JSON before uploading
    try:
        with open(metadata_path) as f:
            json.load(f)
    except json.JSONDecodeError as e:
        print(f"  !  Skipping metadata (invalid JSON): {metadata_path.name} — {e}")
        return

    meta_key = f"{PREFIX}{video_path.stem}.json"
    upload_file(client, metadata_path, meta_key, overwrite=overwrite)


def collect_videos(target: Path):
    """Return a list of video files from a file or directory path."""
    if target.is_file():
        if target.suffix.lower() not in VIDEO_EXTENSIONS:
            print(f"WARNING: {target.name} doesn't have a recognized video extension. Uploading anyway.")
        return [target]
    if target.is_dir():
        return sorted(
            p for p in target.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )
    sys.exit(f"ERROR: {target} is not a file or directory.")


def main():
    parser = argparse.ArgumentParser(
        description="Upload videos (and optional JSON metadata) to the DanceVerse R2 bucket.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Upload one video:
      python upload.py my_dance.mp4

  Upload one video with explicit metadata file:
      python upload.py my_dance.mp4 --metadata my_dance_info.json

  Upload every video in a folder (with matching .json sidecars if present):
      python upload.py ./my_videos/

  Re-upload, overwriting what's already in the bucket:
      python upload.py my_dance.mp4 --overwrite
""",
    )
    parser.add_argument("path", help="Path to a video file or a folder of videos.")
    parser.add_argument(
        "--metadata",
        help="Optional JSON metadata file. Only valid when uploading a single video.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite files that already exist in the bucket.",
    )
    args = parser.parse_args()

    target = Path(args.path).expanduser().resolve()
    if not target.exists():
        sys.exit(f"ERROR: Path does not exist: {target}")

    metadata_path = None
    if args.metadata:
        if target.is_dir():
            sys.exit(
                "ERROR: --metadata can only be used with a single video file, not a folder.\n"
                "  For batch uploads, place a matching <name>.json next to each video instead."
            )
        metadata_path = Path(args.metadata).expanduser().resolve()
        if not metadata_path.exists():
            sys.exit(f"ERROR: Metadata file not found: {metadata_path}")

    client = get_client()

    videos = collect_videos(target)
    if not videos:
        sys.exit(f"No video files found in {target}.")

    print(f"Found {len(videos)} video(s). Uploading to s3://{BUCKET}/{PREFIX}")

    failed = []
    for video in videos:
        try:
            upload_video(client, video, metadata_path, args.overwrite)
        except EndpointConnectionError:
            sys.exit(
                "\nERROR: Could not reach R2. Check your internet connection "
                "and that the endpoint in upload.py is correct."
            )
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code in ("InvalidAccessKeyId", "SignatureDoesNotMatch", "AccessDenied"):
                sys.exit(
                    f"\nERROR: Authentication failed ({code}).\n"
                    "  Check R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY in your .env file."
                )
            msg = e.response["Error"].get("Message", "")
            print(f"  x  Failed: {video.name} — {code}: {msg}")
            failed.append(video)
        except Exception as e:
            print(f"  x  Failed: {video.name} — {e}")
            failed.append(video)

    succeeded = len(videos) - len(failed)
    print(f"\nDone. {succeeded}/{len(videos)} video(s) processed successfully.")
    if failed:
        print("Failed files:")
        for f in failed:
            print(f"  - {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
