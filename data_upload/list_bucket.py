#!/usr/bin/env python3
"""
List files currently stored in the DanceVerse R2 bucket.
"""

import argparse

from botocore.exceptions import ClientError, EndpointConnectionError

from r2_utils import BUCKET, PREFIX, format_last_modified, get_client, handle_r2_error, human_size, list_objects


def main():
    parser = argparse.ArgumentParser(
        description="List files under the videos/ prefix in the DanceVerse R2 bucket."
    )
    parser.parse_args()

    client = get_client()

    try:
        objects = list_objects(client, prefix=PREFIX)
    except (ClientError, EndpointConnectionError) as e:
        handle_r2_error(e, action="list bucket contents")

    if not objects:
        print(f"No files found at s3://{BUCKET}/{PREFIX}")
        return

    print(f"Files at s3://{BUCKET}/{PREFIX}")
    print(f"{'Filename':<48} {'Size':>12}  Last modified")
    print("-" * 86)
    for obj in objects:
        name = obj["Key"][len(PREFIX):] if obj["Key"].startswith(PREFIX) else obj["Key"]
        print(
            f"{name:<48} "
            f"{human_size(obj.get('Size', 0)):>12}  "
            f"{format_last_modified(obj.get('LastModified'))}"
        )


if __name__ == "__main__":
    main()
