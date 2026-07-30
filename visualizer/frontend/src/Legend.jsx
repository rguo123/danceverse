import { formatNumericValue } from './format'
import {
  CVD_SAFE_SLOTS,
  OTHER_COLOR,
  OTHER_GROUP,
  SHAPE_GEOMETRY,
  rampT,
  sequential,
} from './palette'

/** SVG twin of drawShape() in Scatter.jsx. Both read the same unit polygons
 *  from palette.js, so a swatch is always exactly the mark it labels. */
export function Glyph({ shape, color, size = 11 }) {
  const c = size / 2
  const r = size * 0.36
  const polys = SHAPE_GEOMETRY[shape]
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
      {polys ? (
        polys.map((poly, i) => (
          <polygon
            key={i}
            fill={color}
            points={poly.map(([x, y]) => `${c + x * r},${c + y * r}`).join(' ')}
          />
        ))
      ) : (
        <circle cx={c} cy={c} r={r} fill={color} />
      )}
    </svg>
  )
}

function NumericLegend({ option }) {
  const stops = [0, 0.25, 0.5, 0.75, 1]
  const fmt = (v) => formatNumericValue(option.field, v)
  // Where the median actually sits on the ramp - the whole point of the log
  // mapping is that this is nowhere near the middle for a skewed field.
  const medPos = Math.max(0.12, Math.min(0.88, rampT(option, option.median)))

  return (
    <div className="legend">
      <div className="legend-title">
        {option.field}
        {option.scale === 'log' && <span className="muted"> · log scale</span>}
      </div>
      <div
        className="ramp"
        style={{
          background: `linear-gradient(to right, ${stops
            .map((s) => sequential(s))
            .join(',')})`,
        }}
      />
      <div className="ramp-labels">
        <span>{fmt(option.min)}</span>
        <span
          className="ramp-median"
          style={{ left: `${medPos * 100}%` }}
          title="median"
        >
          {fmt(option.median)}
        </span>
        <span>{fmt(option.max)}</span>
      </div>
    </div>
  )
}

export default function Legend({ option, scale, isolated, onIsolate }) {
  if (!option) return null
  if (option.kind === 'numeric') return <NumericLegend option={option} />

  const entries = [...scale.slots.entries()]
  const hiddenCount = option.n_unique - entries.length
  const countFor = (value) =>
    option.all.find((a) => a.value === value)?.count ?? ''

  const row = (key, value, label, glyph, count, title) => (
    <li key={key}>
      <button
        className={`legend-row${isolated === value ? ' on' : ''}`}
        onClick={() => onIsolate(isolated === value ? null : value)}
        title={title}
      >
        {glyph}
        <span className="legend-label">{label}</span>
        <span className="legend-count">{count}</span>
      </button>
    </li>
  )

  return (
    <div className="legend">
      <div className="legend-title">
        {option.field}
        <span className="muted"> · {option.n_unique} distinct</span>
      </div>
      <ul className="legend-list">
        {entries.map(([value, s]) =>
          row(
            value,
            value,
            value,
            <Glyph shape={s.shape} color={s.color} />,
            countFor(value),
            'Click to isolate this group'
          )
        )}
        {hiddenCount > 0 &&
          row(
            OTHER_GROUP,
            OTHER_GROUP,
            'Other',
            <Glyph shape="circle" color={OTHER_COLOR} />,
            `${hiddenCount} groups`,
            'Click to isolate everything outside the top groups'
          )}
      </ul>
      {entries.length > CVD_SAFE_SLOTS && (
        <p className="legend-note">
          Only the first {CVD_SAFE_SLOTS} hues are reliably distinguishable for
          colourblind readers in a scatter. Marker shape is the backup channel —
          and clicking a row isolates it against grey, which always works.
        </p>
      )}
    </div>
  )
}
