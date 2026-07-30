"""Exact cosine nearest neighbours.

At 2k x D a full matmul is microseconds, so there is no reason to build an index
and every reason not to - an approximate index would make the eval lie to us.
"""
import numpy as np


def top_k(store, video_id, k=10):
    i = store.index_of.get(video_id)
    if i is None:
        return None

    sims = store.Xn @ store.Xn[i]
    sims[i] = -np.inf  # never return the query as its own neighbour

    k = max(1, min(k, store.count - 1))
    cand = np.argpartition(-sims, k - 1)[:k]
    cand = cand[np.argsort(-sims[cand])]

    return [
        {
            "video_id": store.ids[j],
            "rank": rank,
            "similarity": float(sims[j]),
            # Cosine distance, matching the similarity above.
            "distance": float(1.0 - sims[j]),
        }
        for rank, j in enumerate(cand, start=1)
    ]
