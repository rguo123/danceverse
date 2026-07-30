async function get(path) {
  const res = await fetch(path)
  if (!res.ok) {
    let detail = res.statusText
    try {
      detail = (await res.json()).detail || detail
    } catch {
      /* non-JSON error body */
    }
    throw new Error(`${path}: ${detail}`)
  }
  return res.json()
}

export const fetchDataset = () => get('/api/dataset')
export const fetchItem = (id) => get(`/api/item/${encodeURIComponent(id)}`)
export const fetchNeighbors = (id, k) =>
  get(`/api/neighbors/${encodeURIComponent(id)}?k=${k}`)

export function fetchProjection(method, params) {
  const q = new URLSearchParams({ method })
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') q.set(k, v)
  }
  return get(`/api/projection?${q}`)
}

// <video src> points here; the backend 302s to a fresh presigned R2 url, so the
// browser never holds one that can expire.
export const videoUrl = (id) => `/api/video/${encodeURIComponent(id)}`
export const thumbUrl = (id) => `https://i.ytimg.com/vi/${id}/mqdefault.jpg`
