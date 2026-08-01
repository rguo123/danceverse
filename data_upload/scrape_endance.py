#!/usr/bin/env python3
"""
En Dance Studio channel scraper
===============================
Scrapes videos from https://www.youtube.com/@endancestudio119/videos,
compresses them (via compress.py's encoder), and uploads to the danceverse
R2 bucket under `en-dance/`, together with a running `metadata.csv`.

Flow per video:
    yt-dlp download (<=720p, anonymous, throttled)
      -> ffmpeg re-encode (720p / 30fps / CRF 23, H.264 + faststart)
      -> upload to R2 as en-dance/<video_id>.mp4
      -> append row to metadata.csv (re-uploaded every few videos)
      -> delete local files (unless --keep-local)
      -> random sleep before next video

Only videos with duration <= 120s are taken (longer ones are almost
certainly not class-demo dance videos). Re-running is safe: videos already
present in the bucket or in metadata.csv are skipped.

Anonymity / rate-limit hygiene:
    - No cookies are ever passed to yt-dlp (fully logged-out session).
    - Requests are throttled (--sleep-requests, --limit-rate) plus a random
      20-45s pause between videos.
    - Aborts after 5 consecutive failures instead of hammering YouTube.
    - Set YTDLP_PROXY (or --proxy) to route traffic through a proxy/VPN,
      e.g. socks5://127.0.0.1:9050 for Tor. Without a proxy your real IP
      is used - a system-wide VPN also works and needs no flag.

Usage:
    python3 scrape_endance.py --limit 1 --keep-local     # dry run
    nohup python3 scrape_endance.py --limit 500 >> scrape.log 2>&1 &
"""

import argparse
import csv
import os
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import load_dotenv

from compress import compress_one, probe

# ----- Configuration -----
CHANNEL_URL = "https://www.youtube.com/@endancestudio119/videos"
BUCKET = "danceverse"
ENDPOINT = "https://d735336e9f60aabc9871e1752beab990.r2.cloudflarestorage.com"
PREFIX = "en-dance/"
MAX_DURATION_S = 120          # skip anything longer - probably not a dance video
YTDLP = "/Library/Frameworks/Python.framework/Versions/3.13/bin/yt-dlp"
# The framework Python that yt-dlp runs under has no CA certs installed;
# point it at certifi's bundle or every HTTPS request fails.
import certifi
YTDLP_ENV = {**os.environ, "SSL_CERT_FILE": certifi.where()}

CSV_FIELDS = [
    "video_id", "url", "title", "choreographer", "song", "artist", "studio",
    "upload_date", "duration_sec", "view_count", "like_count", "channel",
    "r2_key", "file_size_bytes", "scraped_at",
]

# Per-video errors that will never succeed on a retry. They say nothing about
# whether YouTube is throttling us, so they must not trip the failure breaker -
# a cluster of adjacent age-gated or taken-down videos would otherwise halt an
# otherwise healthy run. Anything unrecognised still counts, keeping the
# breaker's protective default intact.
PERMANENT_ERROR_SIGNATURES = (
    "sign in to confirm your age",
    "this video is not available",
    "video unavailable",
    "private video",
    "video has been removed",
    "has been terminated",
    "members-only",
    "join this channel",
)
# -------------------------


def is_permanent_failure(msg):
    m = str(msg).lower()
    return any(sig in m for sig in PERMANENT_ERROR_SIGNATURES)


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def get_client():
    load_dotenv(Path(__file__).parent / ".env")
    access_key = os.getenv("R2_ACCESS_KEY_ID")
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY")
    if not access_key or not secret_key:
        sys.exit("ERROR: R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY missing. See .env.example.")
    return boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(signature_version="s3v4", retries={"max_attempts": 5}),
    )


# Titles look like:  mathew " Rhythm Nation / Janet Jackson " @En Dance Studio SHIBUYA
TITLE_RE = re.compile(r'^(?P<choreo>[^"“”]*)["“](?P<quoted>[^"“”]+)["”](?P<rest>.*)$')


def parse_title(title):
    """Best-effort parse of choreographer / song / artist / studio from the title."""
    out = {"choreographer": "", "song": "", "artist": "", "studio": ""}
    m = TITLE_RE.match(title or "")
    if not m:
        return out
    out["choreographer"] = m.group("choreo").strip(" -|")
    quoted = m.group("quoted").strip()
    # Quoted part is usually "Song / Artist"; split on the last " / "
    if " / " in quoted:
        song, artist = quoted.rsplit(" / ", 1)
        out["song"], out["artist"] = song.strip(), artist.strip()
    else:
        out["song"] = quoted
    rest = m.group("rest").strip()
    if "@" in rest:
        out["studio"] = rest.split("@", 1)[1].strip()
    else:
        out["studio"] = rest.strip(" -|")
    return out


def list_channel_videos(scan_count, proxy):
    """Flat-playlist scan of the channel. Returns [(video_id, duration, title)]."""
    cmd = [
        YTDLP, "--no-update", "--flat-playlist",
        "--playlist-items", f"1:{scan_count}",
        "--sleep-requests", "1.5",
        "--print", "%(id)s\t%(duration)s\t%(title)s",
        CHANNEL_URL,
    ]
    if proxy:
        cmd += ["--proxy", proxy]
    log(f"Scanning channel (first {scan_count} entries)...")
    res = subprocess.run(cmd, capture_output=True, text=True, env=YTDLP_ENV)
    if res.returncode != 0:
        sys.exit(f"ERROR: channel scan failed:\n{res.stderr[-2000:]}")
    videos = []
    for line in res.stdout.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        vid, dur, title = parts
        try:
            dur = float(dur)
        except ValueError:
            continue  # unknown duration (live/premiere) - skip, be conservative
        videos.append((vid, dur, title))
    log(f"Scan complete: {len(videos)} entries with known duration.")
    return videos


def ytdlp_error(stderr):
    """Pull the ERROR: line out of yt-dlp's stderr.

    Tailing the last N chars is unreliable: the multi-line EJS/JS-runtime
    warning is long enough to crowd the real error out of the window.
    """
    lines = [ln for ln in (stderr or "").splitlines() if ln.startswith("ERROR:")]
    return lines[-1] if lines else (stderr or "")[-500:]


def download_video(video_id, workdir, proxy):
    """Download one video (<=720p, anonymous, throttled). Returns (mp4_path, info)."""
    import json
    out_tmpl = str(workdir / f"{video_id}_raw.%(ext)s")
    cmd = [
        YTDLP, "--no-update", "--no-progress",
        # never pass cookies: guarantees a logged-out, anonymous session
        "-f", "bv*[height<=720]+ba/b[height<=720]/b",
        "--merge-output-format", "mp4",
        "--write-info-json",
        "--limit-rate", "6M",
        "--sleep-requests", "1.5",
        "--retries", "3",
        "-o", out_tmpl,
        f"https://www.youtube.com/watch?v={video_id}",
    ]
    if proxy:
        cmd += ["--proxy", proxy]
    res = subprocess.run(cmd, capture_output=True, text=True, env=YTDLP_ENV)
    if res.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {ytdlp_error(res.stderr)}")
    mp4 = workdir / f"{video_id}_raw.mp4"
    info_path = workdir / f"{video_id}_raw.info.json"
    if not mp4.exists():
        raise RuntimeError("download finished but mp4 not found")
    info = {}
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
    return mp4, info


def r2_object_exists(client, key):
    try:
        client.head_object(Bucket=BUCKET, Key=key)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return False
        raise


def load_existing_csv(client, csv_path):
    """Resume support: pull the current metadata.csv from R2 if we don't have one."""
    if csv_path.exists():
        pass
    else:
        try:
            client.download_file(BUCKET, PREFIX + "metadata.csv", str(csv_path))
            log("Downloaded existing metadata.csv from R2 (resuming).")
        except ClientError:
            with open(csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()
    with open(csv_path, newline="") as f:
        return {row["video_id"] for row in csv.DictReader(f)}


def append_csv_row(csv_path, row):
    with open(csv_path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)


def upload_csv(client, csv_path):
    client.upload_file(str(csv_path), BUCKET, PREFIX + "metadata.csv",
                       ExtraArgs={"ContentType": "text/csv"})


def main():
    parser = argparse.ArgumentParser(description="Scrape En Dance Studio videos into R2.")
    parser.add_argument("--limit", type=int, default=500,
                        help="Max videos to upload this run (default: 500).")
    parser.add_argument("--target-total", type=int, default=None,
                        help="Stop once metadata.csv holds this many videos in total "
                             "(overrides --limit; counts previously uploaded videos).")
    parser.add_argument("--scan", type=int, default=1500,
                        help="How many channel entries to scan (default: 1500).")
    parser.add_argument("--workdir", default="work",
                        help="Local working directory (default: ./work).")
    parser.add_argument("--keep-local", action="store_true",
                        help="Keep downloaded/compressed files (for dry runs).")
    parser.add_argument("--min-sleep", type=float, default=20,
                        help="Min seconds to sleep between videos (default: 20).")
    parser.add_argument("--max-sleep", type=float, default=45,
                        help="Max seconds to sleep between videos (default: 45).")
    parser.add_argument("--proxy", default=os.getenv("YTDLP_PROXY") or None,
                        help="Proxy URL for yt-dlp, e.g. socks5://127.0.0.1:9050. "
                             "Defaults to $YTDLP_PROXY if set.")
    args = parser.parse_args()

    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    csv_path = workdir / "metadata.csv"

    client = get_client()
    done_ids = load_existing_csv(client, csv_path)
    log(f"{len(done_ids)} video(s) already in metadata.csv - will be skipped.")
    if args.target_total is not None:
        args.limit = max(0, args.target_total - len(done_ids))
        log(f"Target total {args.target_total}: uploading up to {args.limit} more this run.")
        if args.limit == 0:
            log("Target already reached - nothing to do.")
            return
    if args.proxy:
        log(f"Routing yt-dlp through proxy: {args.proxy}")
    else:
        log("No proxy configured - traffic uses your real IP. "
            "Set YTDLP_PROXY or use a system VPN to mask it.")

    candidates = [
        (vid, dur, title) for vid, dur, title in list_channel_videos(args.scan, args.proxy)
        if dur <= MAX_DURATION_S and vid not in done_ids
    ]
    log(f"{len(candidates)} candidate(s) <= {MAX_DURATION_S}s and not yet uploaded.")
    candidates = candidates[:args.limit]
    log(f"Processing up to {len(candidates)} video(s) this run.")

    uploaded = failed = consecutive_failures = 0
    for i, (vid, dur, title) in enumerate(candidates, 1):
        key = f"{PREFIX}{vid}.mp4"
        log(f"[{i}/{len(candidates)}] {vid} ({dur:.0f}s) {title}")
        raw = compressed = info_json = None
        try:
            if r2_object_exists(client, key):
                log("  - already in bucket, skipping")
                continue

            raw, info = download_video(vid, workdir, args.proxy)
            info_json = workdir / f"{vid}_raw.info.json"

            # Double-check the real duration (flat-playlist durations are approximate)
            actual_dur = info.get("duration") or probe(raw)["duration"]
            if actual_dur and actual_dur > MAX_DURATION_S + 5:
                log(f"  - actual duration {actual_dur:.0f}s > {MAX_DURATION_S}s, skipping")
                continue

            compressed = workdir / f"{vid}.mp4"
            r = compress_one(raw, compressed, max_height=720, target_fps=30, crf=23,
                             codec="h264", x264_preset="medium", audio="aac",
                             audio_bitrate="128k", overwrite=True, dry_run=False)
            if r["status"] != "ok":
                raise RuntimeError(f"compression failed ({r['status']})")

            client.upload_file(str(compressed), BUCKET, key,
                               ExtraArgs={"ContentType": "video/mp4"})
            size = compressed.stat().st_size
            log(f"  + uploaded {key} ({size / 1e6:.1f} MB)")

            parsed = parse_title(info.get("title") or title)
            append_csv_row(csv_path, {
                "video_id": vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "title": info.get("title") or title,
                **parsed,
                "upload_date": info.get("upload_date", ""),
                "duration_sec": info.get("duration") or dur,
                "view_count": info.get("view_count", ""),
                "like_count": info.get("like_count", ""),
                "channel": info.get("channel", "En Dance Studio"),
                "r2_key": key,
                "file_size_bytes": size,
                "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
            uploaded += 1
            consecutive_failures = 0
            if uploaded % 5 == 0:
                upload_csv(client, csv_path)
                log("  + metadata.csv synced to R2")
        except Exception as e:
            failed += 1
            log(f"  x failed: {e}")
            if is_permanent_failure(e):
                log("  - permanent per-video error, not counted toward the failure breaker")
            else:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    log("5 consecutive failures - stopping (possible rate limit or block).")
                    break
        finally:
            if not args.keep_local:
                for p in (raw, compressed, info_json):
                    if p and Path(p).exists():
                        Path(p).unlink()

        if i < len(candidates):
            pause = random.uniform(args.min_sleep, args.max_sleep)
            log(f"  ... sleeping {pause:.0f}s")
            time.sleep(pause)

    upload_csv(client, csv_path)
    log(f"Done. {uploaded} uploaded, {failed} failed. metadata.csv synced to R2 at {PREFIX}metadata.csv")


if __name__ == "__main__":
    main()
