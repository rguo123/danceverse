"""FastAPI app for the danceverse embedding visualizer.

Research tooling: single process, everything in memory, no auth. The only thing
it is careful about is R2 credentials - those stay server-side and the browser
only ever sees short-lived presigned URLs.
"""
import time

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

import neighbors
import projections
import r2
import store as store_mod
from config import PRESIGN_TTL_SEC

app = FastAPI(title="danceverse visualizer")

# Vite dev server runs on another port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

STORE = None


def log(msg):
    print(f"[api] {msg}", flush=True)


@app.on_event("startup")
def _startup():
    global STORE
    STORE = store_mod.load(log=log)
    # Fail at boot on missing credentials rather than on the first video click.
    r2.get_client()
    log(f"projection methods available: {', '.join(projections.METHODS)}")
    if not projections.UMAP_AVAILABLE:
        log(f"  umap disabled: {projections.UMAP_ERROR}")


def get_store():
    if STORE is None:
        raise HTTPException(503, "store not loaded yet")
    return STORE


@app.get("/api/dataset")
def dataset():
    """Whole table in one response - at 1-2k rows there is no reason to page."""
    s = get_store()
    return {
        "stats": s.stats,
        "methods": projections.METHODS,
        "color_options": s.color_options,
        "items": [
            {
                "index": it["index"],
                "video_id": it["video_id"],
                "title": it["metadata"].get("title", ""),
                "choreographer": it["metadata"].get("choreographer", ""),
                "song": it["metadata"].get("song", ""),
                "artist": it["metadata"].get("artist", ""),
                "studio": it["metadata"].get("studio", ""),
                "duration_sec": it["metadata"].get("duration_sec", ""),
                "groups": it["groups"],
                "numbers": it["numbers"],
                "placeholder": it["placeholder"],
            }
            for it in s.items
        ],
    }


@app.get("/api/projection")
def projection(
    method: str = Query("umap"),
    perplexity: float | None = None,
    n_neighbors: int | None = None,
    min_dist: float | None = None,
    seed: int | None = None,
):
    s = get_store()
    raw = {
        "perplexity": perplexity,
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "seed": seed,
    }
    t0 = time.perf_counter()
    try:
        params, coords, cached = projections.project(s, method, raw, log=log)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(501, str(e)) from e
    return {
        "method": method,
        "params": params,
        "cached": cached,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "points": np.asarray(coords).round(5).tolist(),
    }


@app.get("/api/neighbors/{video_id}")
def get_neighbors(video_id: str, k: int = Query(8, ge=1, le=50)):
    s = get_store()
    result = neighbors.top_k(s, video_id, k)
    if result is None:
        raise HTTPException(404, f"{video_id} has no embedding")
    return {"video_id": video_id, "k": len(result), "neighbors": result}


@app.get("/api/item/{video_id}")
def item(video_id: str):
    s = get_store()
    it = s.item(video_id)
    if it is None:
        raise HTTPException(404, f"{video_id} not found")
    return {
        "video_id": video_id,
        "index": it["index"],
        "metadata": it["metadata"],
        "description": it["description"],
        "placeholder": it["placeholder"],
    }


@app.get("/api/video/{video_id}")
def video(video_id: str):
    """302 to a fresh presigned R2 url.

    The frontend points <video src> straight at this endpoint, so it never holds
    a URL that can expire: if a presign lapses mid-session the browser refetches
    here and gets a new one. R2 serves the Range requests directly, and the
    videos are encoded +faststart so seeking works.
    """
    s = get_store()
    if video_id not in s.index_of:
        raise HTTPException(404, f"{video_id} not found")
    url = r2.presign(video_id, PRESIGN_TTL_SEC)
    return RedirectResponse(url, status_code=302, headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health():
    return {"ok": STORE is not None, "count": STORE.count if STORE else 0}
