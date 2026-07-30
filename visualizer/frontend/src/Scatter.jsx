import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { select } from 'd3-selection'
import { zoom, zoomIdentity } from 'd3-zoom'
import { INK, SHAPE_GEOMETRY, SURFACE } from './palette'
import { thumbUrl } from './api'

const PAD = 30
const HIT_RADIUS = 14
const TRANSITION_MS = 700

/** Draw one glyph from the shared unit-polygon table in palette.js, which
 *  Legend.jsx renders as SVG from the same source. */
function drawShape(ctx, shape, x, y, r) {
  ctx.beginPath()
  const polys = SHAPE_GEOMETRY[shape]
  if (!polys) {
    ctx.arc(x, y, r, 0, Math.PI * 2)
    return
  }
  for (const poly of polys) {
    poly.forEach(([px, py], i) => {
      const sx = x + px * r
      const sy = y + py * r
      if (i === 0) ctx.moveTo(sx, sy)
      else ctx.lineTo(sx, sy)
    })
    ctx.closePath()
  }
}

export default function Scatter({
  items,
  coords,
  encode,
  selectedId,
  selectedIndex,
  neighborIds,
  highlightIds,
  onSelect,
}) {
  const canvasRef = useRef(null)
  const wrapRef = useRef(null)
  const transformRef = useRef(zoomIdentity)
  const screenRef = useRef([])          // screen xy per index, for hit testing
  const renderedRef = useRef(null)      // coords currently on screen (animation source)
  const animRef = useRef(null)
  const [size, setSize] = useState({ w: 800, h: 600 })
  // One piece of state: which point is under the cursor and where the cursor is.
  // Splitting these meant every handler had to set both in lockstep.
  const [hover, setHover] = useState(null)

  // Map does double duty: membership test and rank/similarity lookup.
  const neighborRank = useMemo(() => {
    const m = new Map()
    ;(neighborIds || []).forEach((n) => m.set(n.video_id, n))
    return m
  }, [neighborIds])

  // --- sizing -------------------------------------------------------------
  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      if (width > 0 && height > 0) setSize({ w: width, h: height })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // --- draw ---------------------------------------------------------------
  const draw = useCallback(
    (drawCoords) => {
      const canvas = canvasRef.current
      if (!canvas || !drawCoords) return
      const dpr = window.devicePixelRatio || 1
      const { w, h } = size
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr
        canvas.height = h * dpr
      }
      const ctx = canvas.getContext('2d')
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, w, h)

      const t = transformRef.current
      const base = Math.min(w, h) / 2 - PAD
      const cx = w / 2
      const cy = h / 2

      const screen = new Array(drawCoords.length)
      for (let i = 0; i < drawCoords.length; i++) {
        const [x, y] = drawCoords[i]
        screen[i] = [t.applyX(cx + x * base), t.applyY(cy - y * base)]
      }
      screenRef.current = screen

      const r = Math.max(2.2, 3.4 * Math.min(2.4, Math.sqrt(t.k)))
      const selIdx = selectedIndex ?? -1

      // Pass 1: everything not called out, dimmed if a filter is active.
      const filtering = highlightIds && highlightIds.size > 0
      for (let i = 0; i < items.length; i++) {
        const id = items[i].video_id
        if (id === selectedId || neighborRank.has(id)) continue
        const [sx, sy] = screen[i]
        if (sx < -20 || sx > w + 20 || sy < -20 || sy > h + 20) continue
        const enc = encode.of(items[i])
        const muted = filtering && !highlightIds.has(id)
        // Keep muted points faintly visible: the shape of the whole cloud is
        // the context that makes an isolated group meaningful.
        ctx.globalAlpha = muted ? 0.16 : 0.82
        ctx.fillStyle = muted ? INK.axis : enc.color
        drawShape(ctx, muted ? 'circle' : enc.shape, sx, sy, muted ? r * 0.7 : r)
        ctx.fill()
      }
      ctx.globalAlpha = 1

      // Pass 2: links from the selected point to its neighbours. Reading the
      // links is how you judge whether the projection agrees with the metric -
      // long links mean t-SNE/UMAP separated things the embedding calls close.
      if (selIdx >= 0 && neighborRank.size) {
        const [px, py] = screen[selIdx]
        ctx.lineWidth = 2
        for (let i = 0; i < items.length; i++) {
          const n = neighborRank.get(items[i].video_id)
          if (!n) continue
          const [nx, ny] = screen[i]
          ctx.globalAlpha = 0.16 + 0.5 * Math.max(0, n.similarity)
          ctx.strokeStyle = INK.secondary
          ctx.beginPath()
          ctx.moveTo(px, py)
          ctx.lineTo(nx, ny)
          ctx.stroke()
        }
        ctx.globalAlpha = 1
      }

      // Pass 3: neighbours, ringed in the surface colour so they read as marked
      // even where the cloud is dense.
      for (let i = 0; i < items.length; i++) {
        const id = items[i].video_id
        if (!neighborRank.has(id) || id === selectedId) continue
        const [sx, sy] = screen[i]
        const enc = encode.of(items[i])
        const nr = r + 3.2
        ctx.fillStyle = enc.color
        drawShape(ctx, enc.shape, sx, sy, nr)
        ctx.fill()
        ctx.lineWidth = 2
        ctx.strokeStyle = INK.primary
        ctx.stroke()
        // rank badge, only when there is room for it
        if (t.k > 1.4) {
          const n = neighborRank.get(id)
          ctx.fillStyle = INK.primary
          ctx.font = '600 10px system-ui, -apple-system, sans-serif'
          ctx.textAlign = 'center'
          ctx.textBaseline = 'middle'
          ctx.fillText(String(n.rank), sx, sy - nr - 7)
        }
      }

      // Pass 4: the selection itself.
      if (selIdx >= 0) {
        const [sx, sy] = screen[selIdx]
        const enc = encode.of(items[selIdx])
        ctx.beginPath()
        ctx.arc(sx, sy, r + 10, 0, Math.PI * 2)
        ctx.strokeStyle = INK.primary
        ctx.lineWidth = 2
        ctx.stroke()
        ctx.fillStyle = enc.color
        drawShape(ctx, enc.shape, sx, sy, r + 4)
        ctx.fill()
        ctx.lineWidth = 2.5
        ctx.strokeStyle = SURFACE
        ctx.stroke()
      }

      // Hover ring last so it is never occluded.
      if (hover && screen[hover.index]) {
        const [sx, sy] = screen[hover.index]
        ctx.beginPath()
        ctx.arc(sx, sy, r + 7, 0, Math.PI * 2)
        ctx.strokeStyle = INK.secondary
        ctx.lineWidth = 1.5
        ctx.stroke()
      }
    },
    [items, size, encode, selectedId, selectedIndex, neighborRank, highlightIds, hover]
  )

  // --- animate between projections ---------------------------------------
  useEffect(() => {
    // The hover ring and tooltip refer to screen positions from the previous
    // projection; once points move they are pointing at the wrong thing.
    setHover(null)
  }, [coords])

  useEffect(() => {
    if (!coords) return
    const from = renderedRef.current
    if (animRef.current) cancelAnimationFrame(animRef.current)

    if (!from || from.length !== coords.length) {
      renderedRef.current = coords
      draw(coords)
      return
    }

    const start = performance.now()
    const step = (now) => {
      const p = Math.min(1, (now - start) / TRANSITION_MS)
      // ease-in-out cubic
      const e = p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2
      const mid = coords.map((c, i) => [
        from[i][0] + (c[0] - from[i][0]) * e,
        from[i][1] + (c[1] - from[i][1]) * e,
      ])
      renderedRef.current = mid
      draw(mid)
      if (p < 1) animRef.current = requestAnimationFrame(step)
      else renderedRef.current = coords
    }
    animRef.current = requestAnimationFrame(step)
    return () => animRef.current && cancelAnimationFrame(animRef.current)
  }, [coords]) // eslint-disable-line react-hooks/exhaustive-deps

  // Redraw on anything that changes appearance but not position.
  useEffect(() => {
    draw(renderedRef.current)
  }, [draw])

  // --- zoom ---------------------------------------------------------------
  // `draw` is rebuilt on every hover and selection change, so the zoom
  // behaviour must NOT depend on it: re-running zoom() would install a fresh
  // behaviour whose internal transform is identity, and pan/zoom would reset
  // itself constantly. Attach once, and reach the current draw through a ref.
  const drawRef = useRef(draw)
  drawRef.current = draw
  const zoomRef = useRef(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const z = zoom()
      .scaleExtent([0.6, 60])
      .on('zoom', (event) => {
        transformRef.current = event.transform
        drawRef.current(renderedRef.current)
      })
    zoomRef.current = z
    select(canvas).call(z)
    return () => select(canvas).on('.zoom', null)
  }, [])

  const resetZoom = () => {
    const canvas = canvasRef.current
    if (canvas && zoomRef.current) {
      select(canvas).call(zoomRef.current.transform, zoomIdentity)
    }
  }

  // --- hit testing --------------------------------------------------------
  const pick = (event) => {
    const rect = canvasRef.current.getBoundingClientRect()
    const mx = event.clientX - rect.left
    const my = event.clientY - rect.top
    const screen = screenRef.current
    let best = -1
    let bestD = HIT_RADIUS * HIT_RADIUS
    // 622 points - a linear scan per mousemove is nothing, and it keeps the
    // hit test exactly in sync with what was drawn.
    for (let i = 0; i < screen.length; i++) {
      const dx = screen[i][0] - mx
      const dy = screen[i][1] - my
      const d = dx * dx + dy * dy
      if (d < bestD) {
        bestD = d
        best = i
      }
    }
    return { index: best, mx, my }
  }

  const handleMove = (event) => {
    const { index, mx, my } = pick(event)
    setHover(index >= 0 ? { index, mx, my } : null)
  }

  const handleClick = (event) => {
    const { index } = pick(event)
    if (index >= 0) onSelect(items[index].video_id)
  }

  const hoveredItem = hover ? items[hover.index] : null
  const hoveredNeighbor = hoveredItem && neighborRank.get(hoveredItem.video_id)

  return (
    <div className="scatter-wrap" ref={wrapRef}>
      <canvas
        ref={canvasRef}
        className="scatter-canvas"
        style={{ width: size.w, height: size.h }}
        onMouseMove={handleMove}
        onMouseLeave={() => setHover(null)}
        onClick={handleClick}
      />
      <button className="reset-zoom" onClick={resetZoom} title="Reset zoom">
        reset view
      </button>
      {hoveredItem && (
        <div
          className="tooltip"
          style={{
            left: Math.min(hover.mx + 14, size.w - 250),
            top: Math.min(hover.my + 14, size.h - 150),
          }}
        >
          <img src={thumbUrl(hoveredItem.video_id)} alt="" loading="lazy" />
          <div className="tooltip-body">
            <strong>{hoveredItem.choreographer || '(no choreographer)'}</strong>
            <span>{hoveredItem.song || hoveredItem.title}</span>
            <span className="muted">{hoveredItem.artist}</span>
            {hoveredNeighbor && (
              <span className="tooltip-sim">
                neighbour #{hoveredNeighbor.rank} · sim{' '}
                {hoveredNeighbor.similarity.toFixed(3)}
              </span>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
