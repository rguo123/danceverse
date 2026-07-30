// Field display formatting, in one place.
//
// These columns get formatted in two unrelated views (the colour-ramp legend
// works from the backend's parsed numbers, the detail table from the raw CSV
// strings). Keeping both here stops them drifting apart — they previously
// rendered file sizes at different precision.

const MB = (bytes) => `${(Number(bytes) / 1e6).toFixed(1)} MB`

/** yt-dlp writes upload_date as YYYYMMDD. */
export function formatDateString(raw) {
  const s = String(raw || '')
  return s.length === 8 ? `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)}` : s
}

/** Format a value from an item's `numbers` map (see store.py). upload_date
 *  arrives as Unix epoch days, which is why this is a plain multiply. */
export function formatNumericValue(field, v) {
  if (field === 'upload_date') {
    return new Date(v * 86400000).toISOString().slice(0, 10)
  }
  if (field === 'file_size_bytes') return MB(v)
  return Math.round(v).toLocaleString()
}

/** Format a raw metadata cell for the detail table. */
export function formatMetaValue(field, raw) {
  if (field === 'upload_date') return formatDateString(raw)
  if (field === 'file_size_bytes' && raw) return MB(raw)
  return String(raw ?? '')
}
