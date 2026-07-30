"""Paths and R2 coordinates for the visualizer.

R2 settings mirror the constants at the top of data_upload/scrape_endance.py -
that scraper is the source of truth for where videos actually land. Importing
them is not an option: scrape_endance does a module-level `import certifi` and
`import compress` and hardcodes a framework-Python yt-dlp path, so importing it
would drag the scraper's whole environment into this web server.

Drift here is silent and one-directional: repoint the scraper and the visualizer
keeps handing out presigned URLs that 403. The env vars below override the
READER only - they do not repoint the scraper.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
VIS_ROOT = REPO_ROOT / "visualizer"
DATA_DIR = Path(os.getenv("DANCEVERSE_DATA_DIR", VIS_ROOT / "data"))
CACHE_DIR = Path(__file__).resolve().parent / "cache"

# The scraper keeps credentials in data_upload/.env; reuse them rather than
# asking for a second copy.
ENV_PATH = REPO_ROOT / "data_upload" / ".env"
load_dotenv(ENV_PATH)

BUCKET = os.getenv("R2_BUCKET", "danceverse")
ENDPOINT = os.getenv(
    "R2_ENDPOINT",
    "https://d735336e9f60aabc9871e1752beab990.r2.cloudflarestorage.com",
)
PREFIX = os.getenv("R2_PREFIX", "en-dance/")

# Input files. See visualizer/README.md for the format of each.
METADATA_CSV = DATA_DIR / "metadata.csv"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
IDS_JSON = DATA_DIR / "ids.json"
DESCRIPTIONS_JSONL = DATA_DIR / "descriptions.jsonl"

# Presigned video URLs are handed to <video> tags. An hour is long enough for a
# clip to play and short enough that a leaked URL is not much of a gift.
PRESIGN_TTL_SEC = int(os.getenv("DANCEVERSE_PRESIGN_TTL", "3600"))

# Columns worth colouring by. A whitelist on purpose - inferring types would
# surface r2_key as a 622-unique "category" and scraped_at as a number. A column
# the scraper adds later is simply absent from the colour-by dropdown until
# someone opts it in here, which is the right failure.
CATEGORICAL_FIELDS = ["choreographer", "artist", "song", "studio", "channel"]

# field -> ramp scaling. Declared rather than sniffed from the data: view and
# like counts are known to be heavily right-skewed (median 235 vs max 12.5k), and
# a ratio heuristic would silently flip duration_sec to log the day a 1-second
# clip shows up, relabelling the legend for a field where log means nothing.
NUMERIC_FIELDS = {
    "view_count": "log",
    "like_count": "log",
    "duration_sec": "linear",
    "file_size_bytes": "linear",
    "upload_date": "linear",
}
