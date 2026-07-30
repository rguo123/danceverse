import { useEffect, useState } from 'react'
import { fetchItem, thumbUrl, videoUrl } from './api'
import { formatDateString, formatMetaValue } from './format'
import VideoCard from './VideoCard'

const META_ORDER = [
  'video_id', 'choreographer', 'song', 'artist', 'studio', 'title',
  'upload_date', 'duration_sec', 'view_count', 'like_count', 'channel',
  'r2_key', 'file_size_bytes', 'url', 'scraped_at',
]

function MetadataTable({ metadata }) {
  const keys = [
    ...META_ORDER.filter((k) => k in metadata),
    ...Object.keys(metadata).filter((k) => !META_ORDER.includes(k)),
  ]
  return (
    <table className="kv">
      <tbody>
        {keys.map((k) => {
          const v = formatMetaValue(k, metadata[k])
          return (
            <tr key={k}>
              <th>{k}</th>
              <td>
                {k === 'url' && v ? (
                  <a href={v} target="_blank" rel="noreferrer">
                    {v}
                  </a>
                ) : (
                  v
                )}
              </td>
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

function DescriptionBlock({ description }) {
  if (!description) {
    return (
      <p className="empty">
        No LLM description for this video. Add a line to
        <code> data/descriptions.jsonl</code> keyed by <code>video_id</code>.
      </p>
    )
  }
  const extras = Object.entries(description).filter(
    ([k]) => k !== 'video_id' && k !== 'description'
  )
  return (
    <>
      <p className="llm-text">{description.description}</p>
      {extras.length > 0 && (
        <table className="kv small">
          <tbody>
            {extras.map(([k, v]) => (
              <tr key={k}>
                <th>{k}</th>
                <td>{typeof v === 'object' ? JSON.stringify(v) : String(v)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  )
}

export default function DetailPanel({
  selectedId,
  neighbors,
  itemsById,
  onSelect,
  k,
  onKChange,
}) {
  const [detail, setDetail] = useState(null)
  const [error, setError] = useState(null)
  const [tab, setTab] = useState('llm')

  useEffect(() => {
    if (!selectedId) {
      setDetail(null)
      return
    }
    let live = true
    setError(null)
    fetchItem(selectedId)
      .then((d) => live && setDetail(d))
      .catch((e) => live && setError(e.message))
    return () => {
      live = false
    }
  }, [selectedId])

  if (!selectedId) {
    return (
      <aside className="panel">
        <div className="panel-empty">
          <h2>Nothing selected</h2>
          <p>
            Click a point in the scatter to load its video, its LLM description,
            and its nearest neighbours.
          </p>
          <p className="muted">
            Scroll to zoom · drag to pan · hover a point for a preview.
          </p>
        </div>
      </aside>
    )
  }

  const meta = detail?.metadata || itemsById.get(selectedId) || {}

  return (
    <aside className="panel">
      <div className="player">
        {/* key forces a fresh element per video so the browser re-requests the
            presign redirect instead of reusing a stale one. */}
        <video
          key={selectedId}
          src={videoUrl(selectedId)}
          poster={thumbUrl(selectedId)}
          controls
          autoPlay
          loop
          muted
          playsInline
        />
      </div>

      <header className="panel-head">
        <h2>{meta.choreographer || '(no choreographer)'}</h2>
        <p className="song">
          {meta.song || meta.title}
          {meta.artist ? <span className="muted"> · {meta.artist}</span> : null}
        </p>
        <p className="muted small">
          {meta.studio} · {meta.duration_sec}s · {formatDateString(meta.upload_date)}
          {meta.view_count ? ` · ${Number(meta.view_count).toLocaleString()} views` : ''}
        </p>
      </header>

      {error && <p className="error">{error}</p>}

      <nav className="tabs">
        <button
          className={tab === 'llm' ? 'on' : ''}
          onClick={() => setTab('llm')}
        >
          LLM description
        </button>
        <button
          className={tab === 'meta' ? 'on' : ''}
          onClick={() => setTab('meta')}
        >
          Metadata
        </button>
      </nav>

      <div className="tabbody">
        {tab === 'llm' ? (
          <DescriptionBlock description={detail?.description} />
        ) : (
          <MetadataTable metadata={meta} />
        )}
      </div>

      <div className="neighbors">
        <div className="neighbors-head">
          <h3>Nearest neighbours</h3>
          <label className="kctl">
            k
            <input
              type="range"
              min="3"
              max="10"
              value={k}
              onChange={(e) => onKChange(Number(e.target.value))}
            />
            <span className="kval">{k}</span>
          </label>
        </div>
        <p className="muted small hint">
          Hover a card to preview · click to make it the main video and re-centre
          the search on it.
        </p>
        <div className="nlist">
          {(neighbors || []).map((n) => {
            const it = itemsById.get(n.video_id)
            if (!it) return null
            return (
              <VideoCard
                key={n.video_id}
                item={it}
                neighbor={n}
                onPromote={onSelect}
              />
            )
          })}
        </div>
      </div>
    </aside>
  )
}
