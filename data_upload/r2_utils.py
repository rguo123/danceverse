#!/usr/bin/env python3
"""
Shared Cloudflare R2 helpers for DanceVerse upload/download scripts.
"""

import os
import sys
from datetime import timezone
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, EndpointConnectionError
from dotenv import load_dotenv


# ----- Configuration (edit here to change defaults) -----
BUCKET = "danceverse"
ENDPOINT = "https://d735336e9f60aabc9871e1752beab990.r2.cloudflarestorage.com"
PREFIX = "en-dance/" # "videos/"  # Folder inside the bucket. Keep the trailing slash.
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
# --------------------------------------------------------


def get_client():
    """Build an S3 client configured for Cloudflare R2."""
    load_dotenv(Path(__file__).with_name(".env"))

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


def list_objects(client, prefix=PREFIX):
    """Return file objects under prefix, sorted by key."""
    paginator = client.get_paginator("list_objects_v2")
    objects = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"] == prefix or obj["Key"].endswith("/"):
                continue
            objects.append(obj)
    return sorted(objects, key=lambda obj: obj["Key"].lower())


def is_video_key(key):
    """True when an R2 key looks like a supported video file."""
    return Path(key).suffix.lower() in VIDEO_EXTENSIONS


def human_size(n):
    """Format bytes as a compact human-readable size."""
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def format_last_modified(value):
    """Format boto3 LastModified values consistently."""
    if value is None:
        return "-"
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def handle_r2_error(error, action="access R2"):
    """Print a friendly message for common R2 connection/auth failures."""
    if isinstance(error, EndpointConnectionError):
        sys.exit(
            f"\nERROR: Could not {action}. Check your internet connection "
            "and that the R2 endpoint is correct."
        )

    if isinstance(error, ClientError):
        code = error.response["Error"]["Code"]
        if code in ("InvalidAccessKeyId", "SignatureDoesNotMatch", "AccessDenied"):
            sys.exit(
                f"\nERROR: Authentication failed ({code}).\n"
                "  Check R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY in your .env file."
            )
        msg = error.response["Error"].get("Message", "")
        sys.exit(f"\nERROR: Could not {action} — {code}: {msg}")

    raise error
