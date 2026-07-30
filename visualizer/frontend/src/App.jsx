import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Controls from './Controls'
import DetailPanel from './DetailPanel'
import Legend from './Legend'
import Scatter from './Scatter'
import { fetchDataset, fetchNeighbors, fetchProjection } from './api'
import { OTHER_COLOR, OTHER_GROUP, categoricalScale, rampT, sequential } from './palette'

// A t-SNE/UMAP fit costs seconds and is not cached for a param value nobody
// settled on yet, so don't fire one per keystroke in the param inputs.
const PARAM_DEBOUNCE_MS = 400

const DEFAULT_PARAMS = {
  tsne: { perplexity: 30 },
  umap: { n_neighbors: 15, min_dist: 0.1 },
}

export default function App() {
  const [dataset, setDataset] = useState(null)
  const [fatal, setFatal] = useState(null)
  const [status, setStatus] = useState('loading dataset…')

  const [method, setMethod] = useState('umap')
  const [params, setParams] = useState(DEFAULT_PARAMS)
  const [coords, setCoords] = useState(null)

  const [colorField, setColorField] = useState('choreographer')
  const [isolated, setIsolated] = useState(null)
  const [query, setQuery] = useState('')

  const [selectedId, setSelectedId] = useState(null)
  const [neighbors, setNeighbors] = useState(null)
  const [k, setK] = useState(8)

  // --- load dataset -------------------------------------------------------
  useEffect(() => {
    fetchDataset()
      .then((d) => {
        setDataset(d)
        if (d.methods.length && !d.methods.includes('umap')) setMethod(d.methods[0])
      })
      .catch((e) => setFatal(e.message))
  }, [])

  // --- load projection ----------------------------------------------------
  const projReq = useRef(0)
  useEffect(() => {
    if (!dataset) return
    const timer = setTimeout(() => {
      const req = ++projReq.current
      setStatus(`computing ${method}…`)
      fetchProjection(method, params[method] || {})
        .then((r) => {
          if (req !== projReq.current) return // a newer request won
          setCoords(r.points)
          setStatus(
            r.cached ? '' : `${method} fitted in ${(r.elapsed_ms / 1000).toFixed(1)}s`
          )
          if (!r.cached) setTimeout(() => setStatus(''), 2500)
        })
        .catch((e) => {
          if (req === projReq.current) setStatus(`projection failed: ${e.message}`)
        })
    }, PARAM_DEBOUNCE_MS)
    return () => clearTimeout(timer)
  }, [dataset, method, params])

  // --- load neighbours for the selection ----------------------------------
  useEffect(() => {
    if (!selectedId) {
      setNeighbors(null)
      return
    }
    let live = true
    fetchNeighbors(selectedId, k)
      .then((r) => live && setNeighbors(r.neighbors))
      .catch(() => live && setNeighbors([]))
    return () => {
      live = false
    }
  }, [selectedId, k])

  const items = dataset?.items || []

  const itemsById = useMemo(() => {
    const m = new Map()
    items.forEach((it) => m.set(it.video_id, it))
    return m
  }, [items])

  const colorOption = useMemo(
    () => dataset?.color_options.find((o) => o.field === colorField) || null,
    [dataset, colorField]
  )

  const scale = useMemo(() => {
    if (!colorOption || colorOption.kind !== 'categorical') return null
    return categoricalScale(colorOption.all.map((t) => t.value))
  }, [colorOption])

  // How each point is drawn.
  const encode = useMemo(
    () => ({
      of: (item) => {
        if (!colorOption) return { color: OTHER_COLOR, shape: 'circle' }
        if (colorOption.kind === 'numeric') {
          const v = item.numbers?.[colorField]
          if (v === null || v === undefined) {
            return { color: OTHER_COLOR, shape: 'circle' }
          }
          return { color: sequential(rampT(colorOption, v)), shape: 'circle' }
        }
        return scale.lookup(item.groups?.[colorField])
      },
    }),
    [colorOption, colorField, scale]
  )

  // --- highlight set: search results and/or an isolated legend group -------
  const highlightIds = useMemo(() => {
    let ids = null
    const q = query.trim().toLowerCase()
    if (q) {
      ids = new Set(
        items
          .filter((it) =>
            [it.title, it.choreographer, it.song, it.artist, it.studio, it.video_id]
              .join(' ')
              .toLowerCase()
              .includes(q)
          )
          .map((it) => it.video_id)
      )
    }
    if (isolated && colorOption?.kind === 'categorical') {
      const inGroup = (it) => {
        const g = it.groups?.[colorField]
        return isolated === OTHER_GROUP ? !scale.slots.has(g) : g === isolated
      }
      const groupIds = new Set(items.filter(inGroup).map((it) => it.video_id))
      ids = ids ? new Set([...ids].filter((x) => groupIds.has(x))) : groupIds
    }
    return ids
  }, [items, query, isolated, colorField, colorOption, scale])

  // Changing the colour field invalidates whatever group was isolated.
  useEffect(() => setIsolated(null), [colorField])

  const handleParams = useCallback((m, next) => {
    setParams((prev) => ({ ...prev, [m]: next }))
  }, [])

  if (fatal) {
    return (
      <div className="fatal">
        <h1>Could not load the dataset</h1>
        <pre>{fatal}</pre>
        <p>
          Is the backend running on port 8077? Try:
          <br />
          <code>
            cd visualizer/backend && ../.venv/bin/python -m uvicorn main:app --port 8077
          </code>
        </p>
        <p>
          If it started but has no data, generate placeholders:
          <br />
          <code>visualizer/.venv/bin/python visualizer/scripts/make_fake_data.py</code>
        </p>
      </div>
    )
  }

  return (
    <div className="app">
      <Controls
        methods={dataset?.methods || ['umap']}
        method={method}
        onMethod={setMethod}
        params={params}
        onParams={handleParams}
        colorOptions={dataset?.color_options || []}
        colorField={colorField}
        onColorField={setColorField}
        query={query}
        onQuery={setQuery}
        matchCount={highlightIds ? highlightIds.size : 0}
        status={status}
        stats={dataset?.stats}
      />

      <main className="body">
        <section className="plot">
          {coords && dataset ? (
            <Scatter
              items={items}
              coords={coords}
              encode={encode}
              selectedId={selectedId}
              selectedIndex={itemsById.get(selectedId)?.index}
              neighborIds={neighbors}
              highlightIds={highlightIds}
              onSelect={setSelectedId}
            />
          ) : (
            <div className="loading">{status || 'loading…'}</div>
          )}
          <Legend
            option={colorOption}
            scale={scale}
            isolated={isolated}
            onIsolate={setIsolated}
          />
        </section>

        <DetailPanel
          selectedId={selectedId}
          neighbors={neighbors}
          itemsById={itemsById}
          onSelect={setSelectedId}
          k={k}
          onKChange={setK}
        />
      </main>
    </div>
  )
}
