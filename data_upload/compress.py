#!/usr/bin/env python3
"""
DanceVerse Video Compressor
===========================
Compresses dance videos to a research-friendly size/quality before upload.

Defaults (see README for rationale):
    - H.264 (libx264) in MP4, +faststart for streaming
    - Cap height at 720p, preserve aspect, never upscale
    - Cap frame rate at 30 fps, never upsample
    - CRF 23 (x264 default; visually transparent)
    - AAC audio at 128 kbps

Quick start:
    python compress.py path/to/video.mp4
    python compress.py path/to/folder/ --output compressed/
    python compress.py path/to/video.mp4 --preset small

Run `python compress.py --help` for all options.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

# Quality presets: (max_height, target_fps, crf)
PRESETS = {
    "high":   (1080, 30, 21),  # near-archival; good when fine detail matters
    "medium": (720,  30, 23),  # default; right for most pose/movement research
    "small":  (720,  24, 28),  # aggressive; for big batches where size dominates
}


def check_ffmpeg():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit(
            "ERROR: ffmpeg/ffprobe not found on PATH.\n"
            "  Install with: brew install ffmpeg   (macOS)\n"
            "           or:  sudo apt install ffmpeg   (Linux)"
        )


def probe(video_path: Path) -> dict:
    """Return a dict with width, height, fps, duration, size_bytes for a video."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json",
        str(video_path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}

    # r_frame_rate is "num/den"; prefer it over avg (avg can be 0/0 on VFR)
    fps = parse_fps(stream.get("r_frame_rate")) or parse_fps(stream.get("avg_frame_rate")) or 0.0
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": fps,
        "duration": float(fmt.get("duration") or 0.0),
        "size_bytes": video_path.stat().st_size,
    }


def parse_fps(s):
    if not s or s == "0/0":
        return None
    if "/" in s:
        n, d = s.split("/")
        d = float(d)
        if d == 0:
            return None
        return float(n) / d
    return float(s)


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def build_video_filters(src_height: int, src_fps: float, max_height: int, target_fps: int):
    """Build the -vf filter chain. Only downscale/downsample — never the reverse."""
    filters = []
    if src_height and src_height > max_height:
        # scale=-2:H keeps aspect ratio and forces width to a multiple of 2 (x264 needs even dims)
        filters.append(f"scale=-2:{max_height}")
    if src_fps and src_fps > target_fps + 0.01:
        filters.append(f"fps={target_fps}")
    return filters


def compress_one(src: Path, dst: Path, max_height: int, target_fps: int,
                 crf: int, codec: str, x264_preset: str, audio: str,
                 audio_bitrate: str, overwrite: bool, dry_run: bool) -> dict:
    """Compress a single video. Returns a result dict with sizes and status."""
    info = probe(src)

    if dst.exists() and not overwrite:
        return {"src": src, "dst": dst, "status": "skipped",
                "src_size": info["size_bytes"], "dst_size": dst.stat().st_size}

    dst.parent.mkdir(parents=True, exist_ok=True)

    vfilters = build_video_filters(info["height"], info["fps"], max_height, target_fps)
    encoder = {"h264": "libx264", "h265": "libx265"}[codec]

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-stats",
           "-y" if overwrite else "-n",
           "-i", str(src),
           "-c:v", encoder,
           "-preset", x264_preset,
           "-crf", str(crf),
           "-pix_fmt", "yuv420p"]
    if vfilters:
        cmd += ["-vf", ",".join(vfilters)]

    if audio == "drop":
        cmd += ["-an"]
    else:
        cmd += ["-c:a", "aac", "-b:a", audio_bitrate]

    # +faststart moves the moov atom to the front so HTTP players can start before full download
    cmd += ["-movflags", "+faststart", str(dst)]

    if dry_run:
        print("  $ " + " ".join(cmd))
        return {"src": src, "dst": dst, "status": "dry-run",
                "src_size": info["size_bytes"], "dst_size": 0}

    print(f"  > {src.name}  ({info['width']}x{info['height']} @ {info['fps']:.1f}fps, "
          f"{human_size(info['size_bytes'])})")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        return {"src": src, "dst": dst, "status": "failed",
                "src_size": info["size_bytes"], "dst_size": 0}

    return {"src": src, "dst": dst, "status": "ok",
            "src_size": info["size_bytes"], "dst_size": dst.stat().st_size}


def collect_videos(target: Path):
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.rglob("*")
                      if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    sys.exit(f"ERROR: {target} is not a file or directory.")


def derive_output_path(src: Path, src_root: Path, output_dir: Path | None, suffix: str) -> Path:
    """Where the compressed file goes.
    - With --output: mirror the input tree under output_dir
    - Without:       sibling file named <stem><suffix>.mp4
    """
    if output_dir is None:
        return src.with_name(f"{src.stem}{suffix}.mp4")
    rel = src.relative_to(src_root) if src_root in src.parents or src == src_root else Path(src.name)
    return (output_dir / rel).with_suffix(".mp4")


def print_info(videos):
    """--info mode: just describe what's there, don't encode."""
    total = 0
    for v in videos:
        try:
            i = probe(v)
        except subprocess.CalledProcessError:
            print(f"  ?  {v.name} — could not probe")
            continue
        total += i["size_bytes"]
        print(f"  - {v.name}: {i['width']}x{i['height']} @ {i['fps']:.1f}fps, "
              f"{i['duration']:.1f}s, {human_size(i['size_bytes'])}")
    print(f"\nTotal: {len(videos)} video(s), {human_size(total)}")


def main():
    parser = argparse.ArgumentParser(
        description="Compress dance videos to a research-friendly size before upload.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Compress one video (writes my_dance_compressed.mp4 next to it):
      python compress.py my_dance.mp4

  Compress a folder into a separate output directory:
      python compress.py ./raw/ --output ./compressed/

  Smaller files (720p, 24fps, CRF 28):
      python compress.py ./raw/ --preset small

  Just inspect — show resolution / fps / size, don't encode:
      python compress.py ./raw/ --info

  Custom knobs:
      python compress.py my_dance.mp4 --max-height 1080 --fps 30 --crf 22
""",
    )
    parser.add_argument("path", help="Path to a video file or a folder of videos.")
    parser.add_argument("-o", "--output", help="Output directory. Defaults to writing next to each input.")
    parser.add_argument("--preset", choices=list(PRESETS), default="medium",
                        help="Quality preset (default: medium).")
    parser.add_argument("--max-height", type=int, help="Override preset: max output height in pixels.")
    parser.add_argument("--fps", type=int, help="Override preset: cap output fps.")
    parser.add_argument("--crf", type=int, help="Override preset: x264/x265 CRF (lower = better; 18-28 typical).")
    parser.add_argument("--codec", choices=["h264", "h265"], default="h264",
                        help="Video codec (default: h264 — best compatibility).")
    parser.add_argument("--x264-preset", default="medium",
                        choices=["ultrafast", "superfast", "veryfast", "faster", "fast",
                                 "medium", "slow", "slower", "veryslow"],
                        help="x264/x265 speed preset (slower = smaller file, default: medium).")
    parser.add_argument("--no-audio", action="store_true", help="Drop the audio track.")
    parser.add_argument("--audio-bitrate", default="128k", help="AAC audio bitrate (default: 128k).")
    parser.add_argument("--suffix", default="_compressed",
                        help="Filename suffix when writing next to input (default: _compressed).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    parser.add_argument("--dry-run", action="store_true", help="Print the ffmpeg command(s) without running.")
    parser.add_argument("--info", action="store_true", help="Print info about each video; do not encode.")
    args = parser.parse_args()

    check_ffmpeg()

    target = Path(args.path).expanduser().resolve()
    if not target.exists():
        sys.exit(f"ERROR: Path does not exist: {target}")

    output_dir = Path(args.output).expanduser().resolve() if args.output else None
    src_root = target if target.is_dir() else target.parent

    videos = collect_videos(target)
    if not videos:
        sys.exit(f"No video files found in {target}.")

    if args.info:
        print_info(videos)
        return

    max_h, fps, crf = PRESETS[args.preset]
    if args.max_height is not None: max_h = args.max_height
    if args.fps is not None:        fps = args.fps
    if args.crf is not None:        crf = args.crf
    audio = "drop" if args.no_audio else "aac"

    print(f"Compressing {len(videos)} video(s) — codec={args.codec}, max-height={max_h}p, "
          f"fps<={fps}, crf={crf}, preset={args.x264_preset}")
    if output_dir:
        print(f"Output: {output_dir}")

    results = []
    for v in videos:
        dst = derive_output_path(v, src_root, output_dir, args.suffix)
        try:
            r = compress_one(v, dst, max_h, fps, crf, args.codec, args.x264_preset,
                             audio, args.audio_bitrate, args.overwrite, args.dry_run)
        except subprocess.CalledProcessError as e:
            print(f"  x  Failed to probe {v.name}: {e}")
            results.append({"src": v, "dst": dst, "status": "failed",
                            "src_size": v.stat().st_size, "dst_size": 0})
            continue
        results.append(r)

        if r["status"] == "ok":
            saved = r["src_size"] - r["dst_size"]
            pct = (saved / r["src_size"] * 100) if r["src_size"] else 0
            print(f"  +  {dst.name}  {human_size(r['src_size'])} -> {human_size(r['dst_size'])} "
                  f"({pct:.0f}% smaller)")
        elif r["status"] == "skipped":
            print(f"  -  Skipped (exists): {dst.name} — use --overwrite to re-encode")
        elif r["status"] == "failed":
            print(f"  x  Failed: {v.name}")

    ok = [r for r in results if r["status"] == "ok"]
    failed = [r for r in results if r["status"] == "failed"]
    in_total = sum(r["src_size"] for r in ok)
    out_total = sum(r["dst_size"] for r in ok)

    print(f"\nDone. {len(ok)}/{len(videos)} encoded.", end="")
    if ok:
        saved = in_total - out_total
        pct = (saved / in_total * 100) if in_total else 0
        print(f" Total: {human_size(in_total)} -> {human_size(out_total)} ({pct:.0f}% smaller).")
    else:
        print()
    if failed:
        print("Failed:")
        for r in failed:
            print(f"  - {r['src']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
