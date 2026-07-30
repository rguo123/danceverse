"""Loads embeddings + metadata + LLM descriptions and joins them on video_id."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date

import numpy as np
import pandas as pd

from config import (
    CATEGORICAL_FIELDS,
    DESCRIPTIONS_JSONL,
    EMBEDDINGS_NPY,
    IDS_JSON,
    METADATA_CSV,
    NUMERIC_FIELDS,
)

EPOCH = date(1970, 1, 1)


def _canon(value):
    """Grouping key for a categorical value.

    The scraped `studio` column contains 'En Dance Studio YOKOHAMA',
    'En Dance Studio Yokohama' and 'En Dance StudioYokohama' as three distinct
    strings for one studio. Collapse case and whitespace so they colour as one.
    """
    if not value:
        return ""
    return re.sub(r"\s+", "", str(value)).casefold()


def _to_number(field, raw):
    """Parse a metadata cell into a float for numeric colouring, or None."""
    if raw is None or raw == "" or (isinstance(raw, float) and np.isnan(raw)):
        return None
    try:
        if field == "upload_date":
            # yt-dlp writes YYYYMMDD. Unix epoch days scales linearly for the
            # colour ramp and is directly usable in JS (v * 86400000).
            s = str(raw).strip().split(".")[0]
            if len(s) != 8:
                return None
            return float((date(int(s[:4]), int(s[4:6]), int(s[6:8])) - EPOCH).days)
        return float(raw)
    except (ValueError, TypeError):
        return None


class DataStore:
    """Everything the API serves, held in memory. 1-2k rows, so this is free."""

    def __init__(self, ids, embeddings, items, color_options, stats):
        self.ids = ids
        self.X = embeddings
        self.items = items
        self.color_options = color_options
        self.stats = stats
        self.index_of = {vid: i for i, vid in enumerate(ids)}
        # L2-normalize once so neighbour search is a single matmul.
        norms = np.linalg.norm(self.X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.Xn = (self.X / norms).astype(np.float32)
        # X never changes for the process lifetime, so the projection cache key
        # only needs computing once.
        self.data_hash = hashlib.sha1(
            np.ascontiguousarray(self.X).tobytes()
        ).hexdigest()[:16]

    @property
    def count(self):
        return len(self.ids)

    def item(self, video_id):
        i = self.index_of.get(video_id)
        return None if i is None else self.items[i]


def _load_metadata():
    if not METADATA_CSV.exists():
        return {}
    df = pd.read_csv(METADATA_CSV, dtype=str, keep_default_na=False)
    if "video_id" not in df.columns:
        raise RuntimeError(f"{METADATA_CSV} has no video_id column")
    # The scraper appends without dedupe; last row wins.
    return {row["video_id"]: dict(row) for row in df.to_dict("records")}


def _load_descriptions():
    if not DESCRIPTIONS_JSONL.exists():
        return {}
    out = {}
    with open(DESCRIPTIONS_JSONL) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise RuntimeError(
                    f"{DESCRIPTIONS_JSONL}:{lineno} is not valid JSON: {e}"
                ) from e
            vid = obj.get("video_id")
            if not vid:
                raise RuntimeError(
                    f"{DESCRIPTIONS_JSONL}:{lineno} has no video_id key"
                )
            out[vid] = obj
    return out


def _build_color_options(items):
    """Classify colourable columns and precompute group labels per item.

    Each item gets `groups[field]` = a display label shared by all spellings of
    that value, and `numbers[field]` = a float. The frontend only has to map
    labels to palette slots.
    """
    options = []

    for field in CATEGORICAL_FIELDS:
        # canonical key -> {raw spelling: count}, so we can show the most common
        # spelling as the group's label.
        spellings = defaultdict(Counter)
        for it in items:
            raw = (it["metadata"].get(field) or "").strip()
            spellings[_canon(raw)][raw or "(none)"] += 1

        totals = Counter(
            {key: sum(c.values()) for key, c in spellings.items()}
        )
        label_for = {
            key: counter.most_common(1)[0][0] for key, counter in spellings.items()
        }
        ranked = [
            {"value": label_for[key], "count": n}
            for key, n in totals.most_common()
            if key  # drop the empty-string group from the legend
        ]
        for it in items:
            key = _canon((it["metadata"].get(field) or "").strip())
            it["groups"][field] = label_for.get(key, "(none)") if key else "(none)"

        options.append(
            {
                "field": field,
                "kind": "categorical",
                "n_unique": len(ranked),
                # Full ranked list; the frontend takes as many as its palette has
                # slots for, so that limit lives in one place (palette.js SERIES).
                "all": ranked,
            }
        )

    for field, scale in NUMERIC_FIELDS.items():
        values = []
        for it in items:
            v = _to_number(field, it["metadata"].get(field))
            it["numbers"][field] = v
            if v is not None:
                values.append(v)
        if not values:
            continue
        options.append(
            {
                "field": field,
                "kind": "numeric",
                "min": min(values),
                "max": max(values),
                "median": float(np.median(values)),
                "scale": scale,
                "n_present": len(values),
            }
        )

    return options


def load(log=print):
    """Read every input file, join on video_id, return a DataStore."""
    if not EMBEDDINGS_NPY.exists():
        raise RuntimeError(
            f"{EMBEDDINGS_NPY} not found. Run scripts/make_fake_data.py to "
            "generate placeholder embeddings, or drop your real ones in."
        )
    if not IDS_JSON.exists():
        raise RuntimeError(f"{IDS_JSON} not found (must accompany embeddings.npy)")

    X = np.load(EMBEDDINGS_NPY).astype(np.float32)
    with open(IDS_JSON) as f:
        ids = json.load(f)
    if X.ndim != 2:
        raise RuntimeError(f"embeddings.npy must be 2-D, got shape {X.shape}")
    if len(ids) != X.shape[0]:
        raise RuntimeError(
            f"ids.json has {len(ids)} entries but embeddings.npy has "
            f"{X.shape[0]} rows - they must be index-aligned"
        )

    metadata = _load_metadata()
    descriptions = _load_descriptions()

    items = []
    for i, vid in enumerate(ids):
        meta = metadata.get(vid)
        placeholder = meta is None
        if placeholder:
            # Embedded but unknown to the scraper. Keep it plottable rather than
            # dropping it silently - a gap here is a pipeline bug worth seeing.
            meta = {"video_id": vid, "title": f"(no metadata) {vid}"}
        items.append(
            {
                "index": i,
                "video_id": vid,
                "metadata": meta,
                "description": descriptions.get(vid),
                "placeholder": placeholder,
                "groups": {},
                "numbers": {},
            }
        )

    color_options = _build_color_options(items)

    n_placeholder = sum(1 for it in items if it["placeholder"])
    n_described = sum(1 for it in items if it["description"])
    stats = {
        "embeddings": int(X.shape[0]),
        "dims": int(X.shape[1]),
        "metadata_rows": len(metadata),
        "joined": len(items) - n_placeholder,
        "missing_metadata": n_placeholder,
        "missing_description": len(items) - n_described,
        "metadata_without_embedding": len(set(metadata) - set(ids)),
    }
    log(
        f"loaded {stats['embeddings']} embeddings ({stats['dims']}d), "
        f"{stats['metadata_rows']} metadata rows -> {stats['joined']} joined"
    )
    if n_placeholder:
        log(f"  WARNING: {n_placeholder} embeddings have no metadata row")
    if stats["metadata_without_embedding"]:
        log(
            f"  note: {stats['metadata_without_embedding']} metadata rows have no "
            "embedding (not plotted)"
        )
    if stats["missing_description"]:
        log(f"  note: {stats['missing_description']} items have no LLM description")

    return DataStore(ids, X, items, color_options, stats)
