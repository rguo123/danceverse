"""R2 access: the same client the scraper uses, plus presigning and metadata sync."""
import functools
import os

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from config import BUCKET, ENDPOINT, ENV_PATH, METADATA_CSV, PREFIX


@functools.lru_cache(maxsize=1)
def get_client():
    """Mirrors get_client() in data_upload/scrape_endance.py so both paths sign
    identically.

    Raises rather than exits: main.py calls this at startup, where a missing .env
    should be a legible boot error, and SystemExit is a BaseException that
    Starlette's middleware would not render if it escaped a request handler.
    """
    access_key = os.getenv("R2_ACCESS_KEY_ID")
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY")
    if not access_key or not secret_key:
        raise RuntimeError(
            f"R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY missing from {ENV_PATH}. "
            "Copy data_upload/.env.example and fill it in."
        )
    return boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(signature_version="s3v4", retries={"max_attempts": 5}),
    )


def presign(video_id, expires):
    """Short-lived GET url for en-dance/<video_id>.mp4."""
    return get_client().generate_presigned_url(
        "get_object",
        Params={"Bucket": BUCKET, "Key": f"{PREFIX}{video_id}.mp4"},
        ExpiresIn=expires,
    )


def sync_metadata(force=False):
    """Pull metadata.csv down from R2 if we don't have a local copy.

    Mirrors the resume logic in scrape_endance.load_existing_csv(). Returns True
    if a download happened.
    """
    if METADATA_CSV.exists() and not force:
        return False
    METADATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    try:
        get_client().download_file(BUCKET, PREFIX + "metadata.csv", str(METADATA_CSV))
        return True
    except ClientError as e:
        raise RuntimeError(
            f"Could not download {PREFIX}metadata.csv from {BUCKET}: {e}"
        ) from e
