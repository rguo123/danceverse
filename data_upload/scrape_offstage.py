#!/usr/bin/env python3
"""
Offstage Dance Studio channel scraper
=====================================
Scrapes videos from https://www.youtube.com/@offstagebygrv/videos,
compresses them (via compress.py's encoder), and uploads to the danceverse
R2 bucket under `offstage/`, together with a running `metadata.csv`.

Sibling of scrape_endance.py - same flow, same anonymity/rate-limit hygiene.
What differs is the channel, the R2 prefix, the duration window, and the
title parser (Offstage titles use a completely different convention).

Flow per video:
    yt-dlp download (<=720p, anonymous, throttled)
      -> ffmpeg re-encode (720p / 30fps / CRF 23, H.264 + faststart)
      -> upload to R2 as offstage/<video_id>.mp4
      -> append row to metadata.csv (re-uploaded every few videos)
      -> delete local files (unless --keep-local)
      -> random sleep before next video

Only videos with duration in [20s, 90s] are taken. Re-running is safe:
videos already present in the bucket or in metadata.csv are skipped.

Anonymity / rate-limit hygiene:
    - No cookies are ever passed to yt-dlp (fully logged-out session).
    - Requests are throttled (--sleep-requests, --limit-rate) plus a random
      20-45s pause between videos.
    - Aborts after 5 consecutive failures instead of hammering YouTube.
    - Set YTDLP_PROXY (or --proxy) to route traffic through a proxy/VPN,
      e.g. socks5://127.0.0.1:9050 for Tor. Without a proxy your real IP
      is used - a system-wide VPN also works and needs no flag.

Usage:
    python3 scrape_offstage.py --limit 1 --keep-local           # dry run
    python3 scrape_offstage.py --parse-only                     # check the title parser
    nohup python3 scrape_offstage.py --target-total 1000 --scan 2000 >> scrape_offstage.log 2>&1 &
"""

import argparse
import csv
import os
import random
import re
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
CHANNEL_URL = "https://www.youtube.com/@offstagebygrv/videos"
BUCKET = "danceverse"
ENDPOINT = "https://d735336e9f60aabc9871e1752beab990.r2.cloudflarestorage.com"
PREFIX = "offstage/"
MIN_DURATION_S = 20           # skip anything shorter - clips/teasers, not a full routine
MAX_DURATION_S = 90           # skip anything longer - class recordings, not a dance video
DURATION_TOLERANCE_S = 5      # slack when re-checking the real duration post-download
YTDLP = "/Library/Frameworks/Python.framework/Versions/3.13/bin/yt-dlp"
# The framework Python that yt-dlp runs under has no CA certs installed;
# point it at certifi's bundle or every HTTPS request fails.
import certifi
YTDLP_ENV = {**os.environ, "SSL_CERT_FILE": certifi.where()}

CSV_FIELDS = [
    "video_id", "url", "title", "choreographer", "song", "artist", "studio",
    "category", "upload_date", "duration_sec", "view_count", "like_count",
    "channel", "r2_key", "file_size_bytes", "scraped_at",
]
# -------------------------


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


# Titles look like:
#   Derrique Daniels choreography to "Break It Off" by Rihanna at Offstage Dance Studio
# with a long tail of variations: "Choreography"/"K-pop cover"/"beginner heels
# choreography", "by"/"BY", a "(Remix)" note outside the quotes, a truncated
# "at Offstage", and a handful of titles where one of the quotes is missing.
QUOTE_CHARS = '"“”‘’'          # stripped from extracted fields
QUOTE_DELIMS = '"“”'           # only these count as song delimiters
QUOTED_RE = re.compile(r'["“”]\s*(?P<song>[^"“”]+?)\s*["“”]')
_MODIFIERS = (r'(?:k-?\s?pop|beginner|beg|intermediate|int|advanced|adv|heels|'
              r'open|class|kids|teen|adult|jazz|funk|contemporary|original)')
_ROLES = r'(?:choreography|choreograph|choreo|cover|routine|combo|freestyle|performance|class)'
# e.g. "beginner heels choreography to", "K-pop cover to", "Choreography"
ROLE_RE = re.compile(rf'\b(?:{_MODIFIERS}\s+)*{_ROLES}\b(?:\s+{_ROLES})*\s*(?:\bto\b)?', re.I)
BY_SPLIT_RE = re.compile(r'\s+by\s+', re.I)
BY_RE = re.compile(r'^\s*(?:\((?P<note>[^)]*)\)\s*)?by\s+(?P<artist>.+?)\s*$', re.I | re.S)
AT_SPLIT_RE = re.compile(r'\s+at\s+')


def _clean_song(text):
    """Trim wrapper punctuation without eating a song's own trailing apostrophe
    (e.g. "Buzzin'" / "Moonwalkin'" must survive intact)."""
    return text.strip(" -|," + QUOTE_DELIMS).lstrip("‘’").strip()


def _split_studio(text):
    """Peel a trailing 'at <...Offstage...>' off `text`. Returns (rest, studio)."""
    parts = AT_SPLIT_RE.split(text)
    if len(parts) > 1 and "offstage" in parts[-1].lower():
        return " at ".join(parts[:-1]).strip(), parts[-1].strip(" -|.")
    return text, ""


def _split_role(prefix):
    """Split '<choreographer> <role phrase> [song]'. Returns (choreographer, category, leftover)."""
    m = ROLE_RE.search(prefix)
    if not m:
        return prefix.strip(" -|," + QUOTE_CHARS), "", ""
    choreographer = prefix[:m.start()].strip(" -|,+&")
    # a stray trailing connector ("... + Mark Tullen to") is not part of a name
    choreographer = re.sub(r'\s+(?:to|by|x|and|&|\+)$', "", choreographer, flags=re.I).strip()
    return choreographer, m.group(0).strip(" -|"), _clean_song(prefix[m.end():])


def parse_title(title):
    """Best-effort parse of choreographer / song / artist / studio / category from the title.

    Never raises and never partially fails: unparseable titles come back with
    every field empty, so the video still gets uploaded with its raw title.
    """
    out = {"choreographer": "", "song": "", "artist": "", "studio": "", "category": ""}
    text = (title or "").strip()
    if not text:
        return out
    song = suffix = ""

    m = QUOTED_RE.search(text)
    if m:
        prefix, song, suffix = text[:m.start()], m.group("song"), text[m.end():].strip()
    else:
        idx = next((i for i, c in enumerate(text) if c in QUOTE_DELIMS), -1)
        if idx >= 0 and text[idx] in '“"' and BY_SPLIT_RE.search(text[idx + 1:]):
            # opening quote never closed: the song runs up to the last " by "
            prefix, rest = text[:idx], text[idx + 1:].strip()
            rest, out["studio"] = _split_studio(rest)
            bits = BY_SPLIT_RE.split(rest)
            song, suffix = " by ".join(bits[:-1]), "by " + bits[-1].strip()
        elif idx >= 0:
            # closing quote only: the song sits at the tail of the prefix
            prefix, suffix = text[:idx], text[idx + 1:].strip()
        else:
            # no quotes at all: fall back to "<role> to <song> by <artist>"
            rest, out["studio"] = _split_studio(text)
            bits = BY_SPLIT_RE.split(rest)
            if len(bits) < 2 or not ROLE_RE.search(bits[0]):
                return out       # not a choreography title (class recording, event recap, ...)
            prefix, suffix = " by ".join(bits[:-1]), "by " + bits[-1].strip()

    out["choreographer"], out["category"], leftover = _split_role(prefix)
    if leftover and not song.strip():
        song = leftover
    out["song"] = _clean_song(song)

    if suffix:
        if not out["studio"]:
            suffix, out["studio"] = _split_studio(suffix)
        bm = BY_RE.match(suffix)
        if bm:
            out["artist"] = bm.group("artist").strip(" -|,")
            if bm.group("note"):     # "(Remix)" etc. sits outside the quotes
                out["song"] = f'{out["song"]} ({bm.group("note").strip()})'
        else:
            out["artist"] = suffix.strip(" -|,")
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
        raise RuntimeError(f"yt-dlp failed: {res.stderr[-500:]}")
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


def parse_only(scan_count, proxy):
    """Scan the channel and print how the title parser handles it. Downloads nothing."""
    videos = list_channel_videos(scan_count, proxy)
    in_window = [v for v in videos if MIN_DURATION_S <= v[1] <= MAX_DURATION_S]
    log(f"{len(in_window)}/{len(videos)} in the "
        f"{MIN_DURATION_S}-{MAX_DURATION_S}s window.")
    unparsed = []
    for vid, dur, title in in_window:
        p = parse_title(title)
        if not (p["choreographer"] and p["song"] and p["artist"]):
            unparsed.append((vid, title, p))
    ok = len(in_window) - len(unparsed)
    pct = 100 * ok / len(in_window) if in_window else 0
    log(f"Fully parsed: {ok}/{len(in_window)} ({pct:.1f}%)")
    for vid, title, p in unparsed:
        log(f"  ? {vid} {title}\n      -> {p}")
    for vid, dur, title in in_window[:5]:
        log(f"  . {title}\n      -> {parse_title(title)}")


def main():
    parser = argparse.ArgumentParser(description="Scrape Offstage Dance Studio videos into R2.")
    parser.add_argument("--limit", type=int, default=500,
                        help="Max videos to upload this run (default: 500).")
    parser.add_argument("--target-total", type=int, default=None,
                        help="Stop once metadata.csv holds this many videos in total "
                             "(overrides --limit; counts previously uploaded videos).")
    parser.add_argument("--scan", type=int, default=2000,
                        help="How many channel entries to scan (default: 2000).")
    parser.add_argument("--workdir", default="work_offstage",
                        help="Local working directory (default: ./work_offstage).")
    parser.add_argument("--keep-local", action="store_true",
                        help="Keep downloaded/compressed files (for dry runs).")
    parser.add_argument("--min-sleep", type=float, default=20,
                        help="Min seconds to sleep between videos (default: 20).")
    parser.add_argument("--max-sleep", type=float, default=45,
                        help="Max seconds to sleep between videos (default: 45).")
    parser.add_argument("--proxy", default=os.getenv("YTDLP_PROXY") or None,
                        help="Proxy URL for yt-dlp, e.g. socks5://127.0.0.1:9050. "
                             "Defaults to $YTDLP_PROXY if set.")
    parser.add_argument("--parse-only", action="store_true",
                        help="Scan the channel and report title-parse coverage, then exit.")
    args = parser.parse_args()

    if args.parse_only:
        parse_only(args.scan, args.proxy)
        return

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
        if MIN_DURATION_S <= dur <= MAX_DURATION_S and vid not in done_ids
    ]
    log(f"{len(candidates)} candidate(s) in {MIN_DURATION_S}-{MAX_DURATION_S}s "
        f"and not yet uploaded.")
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
            if actual_dur and not (MIN_DURATION_S - DURATION_TOLERANCE_S
                                   <= actual_dur
                                   <= MAX_DURATION_S + DURATION_TOLERANCE_S):
                log(f"  - actual duration {actual_dur:.0f}s outside "
                    f"{MIN_DURATION_S}-{MAX_DURATION_S}s, skipping")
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
                "channel": info.get("channel", "Offstage Dance Studio"),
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
            consecutive_failures += 1
            log(f"  x failed: {e}")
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
    log(f"Done. {uploaded} uploaded, {failed} failed. "
        f"metadata.csv synced to R2 at {PREFIX}metadata.csv")


if __name__ == "__main__":
    main()
