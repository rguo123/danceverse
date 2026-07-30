"""2-D projections of the embedding matrix, cached on disk by params.

Both projectors use cosine distance, matching neighbors.py. If the scatter used
euclidean while the neighbour list used cosine, points that look far apart would
still be returned as neighbours and the plot would quietly mislead.
"""
import hashlib
import json

import numpy as np

from config import CACHE_DIR

try:
    import umap  # noqa: F401

    UMAP_AVAILABLE = True
    UMAP_ERROR = None
except Exception as e:  # numba/llvmlite are fragile on new Pythons
    UMAP_AVAILABLE = False
    UMAP_ERROR = str(e)

METHODS = ["tsne"] + (["umap"] if UMAP_AVAILABLE else [])


def normalize_params(method, raw):
    """Clamp and default the params so the cache key is canonical."""
    def num(key, default, lo, hi, cast=float):
        v = raw.get(key)
        if v is None or v == "":
            return default
        try:
            return max(lo, min(hi, cast(v)))
        except (TypeError, ValueError):
            return default

    if method == "tsne":
        return {
            "perplexity": num("perplexity", 30.0, 2.0, 200.0),
            "seed": num("seed", 42, 0, 10**6, int),
        }
    if method == "umap":
        return {
            "n_neighbors": num("n_neighbors", 15, 2, 200, int),
            "min_dist": num("min_dist", 0.1, 0.0, 0.99),
            "seed": num("seed", 42, 0, 10**6, int),
        }
    raise ValueError(f"unknown projection method: {method}")


def _cache_path(method, params, data_hash):
    key = json.dumps({"m": method, "p": params, "d": data_hash}, sort_keys=True)
    digest = hashlib.sha1(key.encode()).hexdigest()[:16]
    return CACHE_DIR / f"{method}-{digest}.npy"


def _fit(method, X, params):
    n = X.shape[0]
    if method == "tsne":
        from sklearn.manifold import TSNE

        # perplexity must stay under the sample count or sklearn refuses.
        perplexity = min(params["perplexity"], max(2.0, (n - 1) / 3.0))
        return TSNE(
            n_components=2,
            metric="cosine",
            init="pca",
            learning_rate="auto",
            perplexity=perplexity,
            random_state=int(params["seed"]),
        ).fit_transform(X)

    import umap

    return umap.UMAP(
        n_components=2,
        metric="cosine",
        n_neighbors=min(params["n_neighbors"], max(2, n - 1)),
        min_dist=params["min_dist"],
        random_state=int(params["seed"]),
    ).fit_transform(X)


def _rescale(coords):
    """Center at 0 and scale so max |coord| is 1.

    Puts t-SNE and UMAP output on the same footing, so the frontend can animate
    between them and use one fixed viewport for both.
    """
    coords = np.asarray(coords, dtype=np.float32)
    coords = coords - coords.mean(axis=0)
    scale = np.abs(coords).max()
    if scale > 0:
        coords = coords / scale
    return coords.astype(np.float32)


def project(store, method, raw_params, log=print):
    if method not in METHODS:
        if method == "umap":
            raise RuntimeError(f"umap-learn unavailable: {UMAP_ERROR}")
        raise ValueError(f"unknown projection method: {method}")

    params = normalize_params(method, raw_params)
    path = _cache_path(method, params, store.data_hash)
    if path.exists():
        return params, np.load(path), True

    log(f"fitting {method} {params} on {store.count} points...")
    coords = _rescale(_fit(method, store.X, params))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, coords)
    return params, coords, False
