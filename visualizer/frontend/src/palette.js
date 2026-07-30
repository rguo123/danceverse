// Validated dark-mode palette. See visualizer/README.md for the numbers.
//
// The hard fact this file has to cope with: a scatter puts every pair of colours
// on screen at once, and only the FIRST THREE slots of this palette clear the
// all-pairs CVD floor. `choreographer` has 241 distinct values. So colour here
// is a cluster-spotting cue, never an identity lookup, and identity is carried
// by three other channels: marker SHAPE (below), the legend label, and
// click-a-legend-row-to-isolate, which reduces the question to one hue vs grey.
//
// The hexes here are restated as CSS custom properties in styles.css (canvas
// cannot read var()); keep the two in step.

export const SURFACE = '#1a1a19'

export const SERIES = [
  '#3987e5', // blue
  '#d95926', // orange
  '#199e70', // aqua
  '#c98500', // yellow
  '#d55181', // magenta
  '#008300', // green
  '#9085e9', // violet
  '#e66767', // red
]

// Slots past this index are not colour-distinguishable in a scatter; the legend
// marks them so the reader knows not to trust hue alone there. This is a claim
// about SERIES[0..2] specifically — reorder SERIES and it must be re-measured
// with the palette validator.
export const CVD_SAFE_SLOTS = 3

// Second, non-colour channel. One glyph per slot, same fixed order.
export const SHAPES = [
  'circle',
  'square',
  'triangle',
  'diamond',
  'plus',
  'cross',
  'triangle-down',
  'hexagon',
]

export const OTHER_COLOR = '#6b6a64'
// Legend sentinel for "everything outside the top slots".
export const OTHER_GROUP = '__other__'

const rotate = (pts, a) =>
  pts.map(([x, y]) => [
    x * Math.cos(a) - y * Math.sin(a),
    x * Math.sin(a) + y * Math.cos(a),
  ])

const bar = (halfW, halfH) => [
  [-halfW, -halfH], [halfW, -halfH], [halfW, halfH], [-halfW, halfH],
]

const PLUS = [bar(0.42, 1.25), bar(1.25, 0.42)]

/**
 * Marker outlines as unit polygons in radius units: {shape: [polygon, ...]}.
 *
 * Single source of geometry for BOTH renderers — Scatter.jsx draws these to
 * canvas, Legend.jsx emits them as SVG. That matters more than it looks: the
 * whole accessibility story rests on a legend swatch being exactly the mark it
 * labels, and if these drifted apart nothing would look broken, it would just
 * be wrong. `circle` has no polygon and is special-cased by both renderers.
 */
export const SHAPE_GEOMETRY = {
  square: [bar(1, 1)],
  triangle: [[[0, -1.2], [1.1, 0.85], [-1.1, 0.85]]],
  'triangle-down': [[[0, 1.2], [1.1, -0.85], [-1.1, -0.85]]],
  diamond: [[[0, -1.3], [1.3, 0], [0, 1.3], [-1.3, 0]]],
  plus: PLUS,
  cross: PLUS.map((poly) => rotate(poly, Math.PI / 4)),
  hexagon: [
    Array.from({ length: 6 }, (_, i) => {
      const a = (Math.PI / 3) * i - Math.PI / 6
      return [Math.cos(a) * 1.15, Math.sin(a) * 1.15]
    }),
  ],
}

// Sequential blue ramp, 100 -> 700, for numeric colouring. Reversed and
// pre-parsed at module load: high value = light = salient on the dark surface.
// The darkest steps are dropped because they vanish into the surface.
const BLUE_RAMP = [
  '#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7',
  '#3987e5', '#2a78d6', '#256abf', '#1c5cab',
]
const RAMP_RGB = BLUE_RAMP.map((h) => [
  parseInt(h.slice(1, 3), 16),
  parseInt(h.slice(3, 5), 16),
  parseInt(h.slice(5, 7), 16),
]).reverse()

/** Sample the blue ramp at t in [0,1]. */
export function sequential(t) {
  const pos = Math.max(0, Math.min(1, t)) * (RAMP_RGB.length - 1)
  const i = Math.floor(pos)
  if (i >= RAMP_RGB.length - 1) return `rgb(${RAMP_RGB[i].join(',')})`
  const a = RAMP_RGB[i]
  const b = RAMP_RGB[i + 1]
  const frac = pos - i
  const mix = a.map((v, k) => Math.round(v + (b[k] - v) * frac))
  return `rgb(${mix[0]},${mix[1]},${mix[2]})`
}

/**
 * Where a value sits on a numeric field's ramp, in [0,1].
 *
 * Used both to colour a mark and to place the legend's median tick — one
 * implementation, so the legend cannot end up describing a ramp the points
 * don't actually use. `option.scale` is decided by the backend.
 */
export function rampT(option, value) {
  const { min: lo, max: hi } = option
  if (option.scale === 'log') {
    const l0 = Math.log1p(lo)
    const l1 = Math.log1p(hi)
    return l1 > l0 ? (Math.log1p(value) - l0) / (l1 - l0) : 0.5
  }
  return hi > lo ? (value - lo) / (hi - lo) : 0.5
}

/** Build the colour+shape assignment for a categorical field.
 *  Order is fixed by frequency and never cycled: past 8 groups everything folds
 *  into a single grey "Other" rather than reusing a hue. */
export function categoricalScale(rankedValues) {
  const slots = new Map()
  rankedValues.slice(0, SERIES.length).forEach((v, i) => {
    slots.set(v, { color: SERIES[i], shape: SHAPES[i], slot: i })
  })
  return {
    slots,
    lookup(value) {
      return slots.get(value) || { color: OTHER_COLOR, shape: 'circle', slot: -1 }
    },
  }
}

// Chrome & ink
export const INK = {
  primary: '#ffffff',
  secondary: '#c3c2b7',
  muted: '#898781',
  grid: '#2c2c2a',
  axis: '#383835',
  border: 'rgba(255,255,255,0.10)',
}
