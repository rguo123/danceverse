# DanceVerse R2 Uploader

Small Python scripts for moving DanceVerse videos in and out of Cloudflare R2:

- `compress.py` — shrink raw dance videos to a research-friendly size before upload.
- `upload.py` — push videos (and optional JSON metadata) to the `danceverse` Cloudflare R2 bucket, under `videos/`.
- `list_bucket.py` — show what is already in `videos/`, including files uploaded by collaborators.
- `sync_from_r2.py` — download bucket videos that are missing from your local `data/videos/` folder.

The typical flow is **compress, then upload**.

## What `upload.py` does

- Uploads one video, or every video in a folder, in a single command.
- Shows a progress bar for each file.
- Skips files that are already in the bucket (so re-running is safe).
- Optionally uploads a JSON metadata file alongside each video.

---

## One-time setup

You need Python 3.9 or newer. To check, open a terminal and run:

```
python3 --version
```

### 1. Install dependencies

From inside this folder:

```
pip install -r requirements.txt
```

If `pip` isn't found, try `pip3` or `python3 -m pip install -r requirements.txt`.

### 2. Add your credentials

Copy `.env.example` to `.env`:

```
cp .env.example .env
```

Then open `.env` in any text editor and paste in the R2 access key and secret access key Richard sent you. The file should look like:

```
R2_ACCESS_KEY_ID=abc123...
R2_SECRET_ACCESS_KEY=xyz789...
```

The `.env` file stays on your machine. Don't commit it to git or share it.

That's it for setup.

---

## How to use

All commands are run from inside this folder.

### Upload one video

```
python upload.py path/to/my_dance.mp4
```

### Upload one video with metadata

If you have a metadata JSON file with extra info about the video:

```
python upload.py path/to/my_dance.mp4 --metadata path/to/my_dance.json
```

### Upload a whole folder of videos

```
python upload.py path/to/folder_of_videos/
```

This finds every video file in the folder (and subfolders) and uploads them one by one. For each video, if there's a matching JSON file with the same name next to it, that metadata gets uploaded automatically too — see "Metadata format" below.

### Re-upload (overwrite) files

By default, files that already exist in the bucket are skipped. To force overwriting:

```
python upload.py path/to/my_dance.mp4 --overwrite
```

### Help

```
python upload.py --help
```

### See what is already in R2

To list everything currently stored under `videos/` in the bucket:

```
python list_bucket.py
```

This prints the filename, size, and last modified date, sorted alphabetically. It uses the same `.env` credentials and R2 config as `upload.py`.

### Download missing videos from R2

To download bucket videos that are not already on your machine:

```
python sync_from_r2.py
```

By default this checks and downloads into:

```
../data/videos/
```

Existing local files are skipped, so re-running is safe. To choose a different local folder:

```
python sync_from_r2.py --output path/to/local_videos/
```

---

## Metadata format

Metadata is just a JSON file. It can contain anything you want — there's no required schema. For example:

```json
{
  "dancer": "Jane Doe",
  "style": "house",
  "venue": "Peridance",
  "date_recorded": "2026-04-12",
  "tags": ["footwork", "freestyle"],
  "notes": "Practice session, two angles"
}
```

### How the script finds metadata for batch uploads

When uploading a folder, for each video the script looks for a sidecar JSON file with one of these names (in order):

1. `<full_video_filename>.json` — e.g. `dance.mp4.json`
2. `<video_stem>.json` — e.g. `dance.json`

If neither exists, the video is uploaded without metadata. That's fine — metadata is always optional.

### What gets uploaded where

In the bucket, things land at:

- Video → `videos/<original_filename>` (e.g. `videos/dance.mp4`)
- Metadata → `videos/<stem>.json` (e.g. `videos/dance.json`)

So the metadata file always ends up named after the video stem, regardless of what you called it locally.

---

## Common errors and fixes

**`ERROR: Missing credentials.`**
You haven't created the `.env` file, or it's missing one of the two keys. Check step 2 of setup.

**`ERROR: Authentication failed (InvalidAccessKeyId / SignatureDoesNotMatch / AccessDenied).`**
The credentials in `.env` are wrong or have been rotated. Ask Richard for fresh ones.

**`ERROR: Could not reach R2.`**
Network problem. Check your internet, then try again. The script can be re-run safely — already-uploaded files will be skipped.

**`ModuleNotFoundError: No module named 'boto3'`** (or `dotenv`, `tqdm`)
Dependencies aren't installed. Run `pip install -r requirements.txt`.

**Upload of one file fails mid-batch.**
The script will log the failure, keep going, and list failed files at the end. Just re-run the same command — successful files get skipped automatically.

---

## Customization

The shared R2 config knobs are in `r2_utils.py`:

```python
BUCKET = "danceverse"
ENDPOINT = "https://d735336e9f60aabc9871e1752beab990.r2.cloudflarestorage.com"
PREFIX = "videos/"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
```

- **`PREFIX`** — change to upload into a different folder inside the bucket (e.g. `"raw_videos/"`). Keep the trailing slash.
- **`VIDEO_EXTENSIONS`** — add or remove file extensions if you have videos in other formats.
- **`BUCKET` / `ENDPOINT`** — only change if Richard tells you to point at a different bucket.

---

## File checklist

This folder should contain:

```
upload.py            # uploads videos to R2
list_bucket.py       # lists files currently in R2
sync_from_r2.py      # downloads missing videos from R2
r2_utils.py          # shared R2 config/client helpers
compress.py          # shrinks videos before upload (optional but recommended)
requirements.txt     # Python dependencies (for R2 scripts)
.env.example         # credentials template
.env                 # your real credentials (you create this — don't share it)
README.md            # this file
```

---

# Compressing videos before upload (`compress.py`)

Raw phone/camera footage is often 4K @ 60fps and hundreds of MB per minute. For dance research we don't need that — body movement is well-captured at 720p @ 30fps, and the smaller files are dramatically faster to download, decode, and run pose estimation on.

## What `compress.py` does

- Re-encodes one video, or every video in a folder, with sensible research defaults.
- Caps height (default 720p) and frame rate (default 30 fps), preserving aspect ratio. Never upscales.
- Reports before/after size and a total saved at the end.
- Has an `--info` mode to inspect resolution / fps / size without encoding.

## One-time setup

The only requirement is **ffmpeg** (which includes `ffprobe`). On macOS:

```
brew install ffmpeg
```

On Ubuntu/Debian:

```
sudo apt install ffmpeg
```

No Python dependencies beyond the standard library — `compress.py` shells out to ffmpeg.

## How to use

```
# Compress one video — writes my_dance_compressed.mp4 next to it
python compress.py my_dance.mp4

# Compress a whole folder into a separate output dir (mirrors subfolder structure)
python compress.py ./raw/ --output ./compressed/

# Just inspect: print resolution / fps / duration / size for each video
python compress.py ./raw/ --info
```

## Quality presets

| Preset    | Max height | FPS | CRF | When to use |
|-----------|-----------:|----:|----:|-------------|
| `high`    | 1080p      | 30  | 21  | Detail matters (hands, fine footwork). Larger files. |
| `medium`  | 720p       | 30  | 23  | **Default.** Right for body-pose research. |
| `small`   | 720p       | 24  | 28  | Big batches where size dominates. |

```
python compress.py ./raw/ --preset small
```

## Defaults and why

These were picked for compatibility with common research tooling (OpenCV, decord, MediaPipe, torchvision) and a good size/quality tradeoff for dance footage:

- **H.264 (libx264) in MP4** — universally decodable. H.265 saves another ~30-50% but breaks some pipelines. Use `--codec h265` if you know your downstream tools support it.
- **720p height cap, aspect preserved, no upscaling** — body keypoints are robust well below 1080p.
- **30 fps cap, no upsampling** — dance research datasets typically run 25-30 fps.
- **CRF 23** — x264 default; visually transparent for most viewers.
- **AAC audio at 128 kbps** — plenty for music. Use `--no-audio` to drop it entirely.
- **`+faststart`** — moves the MP4 index to the front so HTTP players (and R2-served videos) start without waiting for full download.

## Custom knobs

Any preset value can be overridden:

```
python compress.py my_dance.mp4 --max-height 1080 --fps 30 --crf 22
python compress.py my_dance.mp4 --no-audio
python compress.py my_dance.mp4 --x264-preset slow      # ~10-20% smaller, slower encode
python compress.py my_dance.mp4 --dry-run               # print the ffmpeg command, don't run it
```

Run `python compress.py --help` for the full list.

## Typical workflow

```
python compress.py ./raw_videos/ --output ./compressed/
python upload.py ./compressed/
```
