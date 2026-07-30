# danceverse embedding visualizer

A local research tool for evaluating the dance nearest-neighbour search engine.
Project the embeddings to 2D, click a point, watch the video, watch its top-k
neighbours beside it, and read the LLM description that produced the embedding.

The question it exists to answer quickly: **is this neighbour actually a good
match, and why did the model think so?**

Research tooling — single process, everything in memory, no auth, no tests.

```bash
./run.sh          # installs what's missing, starts both servers
```

Then open <http://localhost:5173>.

## Data contracts

Everything is read from `visualizer/data/` (gitignored). Point elsewhere with
`DANCEVERSE_DATA_DIR`.

| File | Format |
|---|---|
| `embeddings.npy` | `float32` array, shape `(N, D)`. Not normalized — the backend normalizes. |
| `ids.json` | `["P7OQJAhj2Pk", ...]`, length `N`, **index-aligned to the embedding rows**. |
| `descriptions.jsonl` | One JSON object per line. |
| `metadata.csv` | A copy of the scraper's CSV (`data_upload/work/metadata.csv`). |

`descriptions.jsonl` lines require `video_id` and `description`; any other keys
are passed through and rendered as a key/value table under the description. That
keeps the format open as the prompt evolves:

```json
{"video_id": "P7OQJAhj2Pk", "description": "A high-energy jazz-funk routine…",
 "model": "claude-opus-5", "prompt_version": "v1"}
```

`metadata.csv` is bootstrapped automatically: copied from
`data_upload/work/metadata.csv` if present, else downloaded from
`s3://danceverse/en-dance/metadata.csv`.

### Joining

The join is on `video_id`, and the **embedding order is canonical** — `ids.json`
defines the point set. Metadata rows without an embedding are not plotted;
embeddings without a metadata row are plotted with a placeholder title rather
than dropped, because a gap there is a pipeline bug you want to see. Startup logs
all the counts:

```
[api] loaded 622 embeddings (256d), 622 metadata rows -> 622 joined
```

### Placeholder data

Before real embeddings exist:

```bash
.venv/bin/python scripts/make_fake_data.py          # --force to overwrite
```

These are **not** random noise — each choreographer gets a centroid and each
artist a smaller offset, so neighbour results are visibly structured and the
scatter shows real clusters. That's what makes it possible to tell "the UI is
wired up correctly" apart from "the UI is showing garbage". Every generated
description is stamped `PLACEHOLDER` and `model: fake/make_fake_data.py` so it
can never be mistaken for a real model output.

## How video playback works

The R2 bucket stays **private**. Credentials live only in the backend, read from
`data_upload/.env` (the same file the scraper uses).

`<video src="/api/video/<id>">` → backend 302s to a freshly presigned R2 URL
(1h TTL, `Cache-Control: no-store`). The browser follows the redirect and issues
Range requests straight to R2, so it never holds a URL that can expire — if a
presign lapses mid-session the next fetch just gets a new one. Videos are encoded
`+faststart` by `data_upload/compress.py`, so seeking works.

Verified end to end:

```
$ curl -sI localhost:8077/api/video/P7OQJAhj2Pk   → 302, location: …r2.cloudflarestorage.com/…
$ curl -sI "<that location>"                      → 200, video/mp4, Accept-Ranges: bytes
$ curl -sI -H 'Range: bytes=0-1023' "<location>"  → 206 Partial Content
```

### The neighbour rail does not load 10 videos

Ten `<video>` elements pulling 10 MB clips would saturate the connection and
stall the main player. So each neighbour card renders as a **YouTube poster
image** (`i.ytimg.com/vi/<id>/mqdefault.jpg` — free, no R2 round-trip) with
`preload="none"` and **no `src` attribute at all**. The `src` is attached on
first hover, and only then does a byte move. Confirmed: with 8 neighbours loaded,
the DOM contains 8 `<img>` and 0 `<video>`.

## API

| Route | Returns |
|---|---|
| `GET /api/dataset` | Whole table in one response — join stats, colour options, all items. At 1-2k rows there is no reason to page. |
| `GET /api/projection?method=umap&n_neighbors=15&min_dist=0.1` | `{points: [[x,y], …]}` index-aligned to `ids`. `method=tsne` takes `perplexity`. |
| `GET /api/neighbors/{video_id}?k=8` | `[{video_id, rank, similarity, distance}]`, self excluded, descending. |
| `GET /api/item/{video_id}` | Full metadata row + description object. |
| `GET /api/video/{video_id}` | 302 → presigned R2 URL. |

Search is client-side: the browser already has every row from `/api/dataset`, so
a server round-trip per keystroke would be pure overhead.

## Design notes worth knowing

**Cosine everywhere.** Both projections use `metric="cosine"`, matching the
neighbour search. If the scatter used euclidean while the neighbour list used
cosine, points that look far apart would still be returned as neighbours and the
plot would quietly mislead you.

**Neighbours are exact.** `Xn @ Xn[i]` plus `argpartition` — microseconds at this
scale. No ANN index, deliberately: an approximate index would make the eval lie.

**Projections are cached** to `backend/cache/<method>-<hash>.npy`, keyed by
`(method, params, data hash)`. Cold fit ≈ 4.7 s for both at 622 points; cached
reads are sub-millisecond. Drop in new embeddings and the hash changes, so the
cache invalidates itself. Param inputs are debounced 400 ms — otherwise typing
`150` into `n_neighbors` would fire three uncached UMAP fits and throw two away.

**Coordinates are rescaled** to centre 0 / max-abs 1, which puts t-SNE and UMAP
on the same footing — that's what makes the animated transition between them
meaningful. Watching which points move is a decent read on projection stability.

**The scatter is hand-rolled canvas 2D**, not a WebGL library. At 1-2k points a
linear hit-test per mousemove is free, and canvas gives direct control over the
things this tool actually needs: neighbour link lines, selection rings, dimming.

**Neighbour link lines** are drawn from the selection to each neighbour, opacity
scaled by similarity. Long links are the interesting signal — they mean the
projection separated things the embedding calls close.

### Colour is a weak channel here, on purpose

`choreographer` has 241 distinct values in 622 videos; `artist` has 438. No
palette can make that an identity lookup. Worse, a scatter puts every pair of
colours on screen simultaneously, and only the **first three slots** of the
validated palette clear the all-pairs colourblind-separation floor (measured:
3 slots pass at CVD ΔE 9.4; adding the 4th drops yellow↔orange to 4.8, a hard
fail).

So colour here is a **cluster-spotting cue, never a lookup**, and identity is
carried by three other channels:

- **Marker shape** — one glyph per palette slot, a genuine non-colour encoding.
- **The legend** — swatch + label + count, with a note stating the 3-slot limit.
- **Click a legend row to isolate** — reduces the question to one hue against
  grey, which always works. This is the real identity tool, along with search.

Top 8 groups get slots; everything else folds into one grey "Other" (233 groups
for `choreographer`) — never a generated 9th hue.

Numeric fields get a sequential blue ramp. `view_count` and `like_count` are
heavily right-skewed (median 235, max 12,553), so `config.NUMERIC_FIELDS` marks
them `log` and the frontend maps them logarithmically — a linear ramp put
~everything in one shade. The legend marks the median tick at its true position
so the skew is visible rather than hidden. The scale is declared per field rather
than sniffed from the data, so one 1-second clip can't silently flip
`duration_sec` to a log ramp.

**Marker geometry lives once**, as unit polygons in `palette.js SHAPE_GEOMETRY`.
`Scatter.jsx` draws them to canvas and `Legend.jsx` emits them as SVG from the
same table — the accessibility story rests on a swatch being exactly the mark it
labels, and duplicated geometry would drift silently.

`studio` is canonicalized for grouping: the scraped data has
`En Dance Studio YOKOHAMA`, `En Dance Studio Yokohama`, and
`En Dance StudioYokohama` as three distinct strings for one studio. Whitespace
and case are collapsed to group them; the most frequent raw spelling becomes the
display label. 6 raw spellings → 4 real groups.

## Layout

```
backend/
  config.py        paths + R2 coords (mirrors scrape_endance.py:56-58)
  r2.py            get_client() lifted from scrape_endance.py:78, presign, sync
  store.py         load + join + colour-option inference
  neighbors.py     exact cosine kNN
  projections.py   t-SNE / UMAP + disk cache
  main.py          FastAPI routes
frontend/src/
  App.jsx          state orchestration
  Scatter.jsx      canvas scatter, zoom, hit test, transitions
  DetailPanel.jsx  main player, metadata, LLM description
  VideoCard.jsx    lazy neighbour card
  Legend.jsx       legend + isolate + SVG glyphs matching the canvas marks
  palette.js       validated palette, shapes, ramps
scripts/
  make_fake_data.py
```

## Note on credentials

Credentials are read from `data_upload/.env` and never leave the backend; the
browser only ever sees presigned URLs. If a key is ever committed or pasted into
a config file, rotate it — R2 keys grant full bucket read/write.
