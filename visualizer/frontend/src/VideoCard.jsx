import { useRef, useState } from 'react'
import { thumbUrl, videoUrl } from './api'

/**
 * A neighbour thumbnail that only becomes a real video when you ask it to.
 *
 * This matters: ten <video> elements eagerly loading 10MB clips would saturate
 * the connection and stall the main player. So the card renders as a YouTube
 * poster image (free, no R2 round-trip) with preload="none" and NO src at all.
 * The src is attached on first hover, and only then does a byte move.
 */
export default function VideoCard({ item, neighbor, onPromote }) {
  const ref = useRef(null)
  const [activated, setActivated] = useState(false)

  const enter = () => {
    setActivated(true)
    const v = ref.current
    if (v) {
      v.muted = true
      v.play().catch(() => {}) // autoplay refusal is not interesting here
    }
  }

  const leave = () => {
    ref.current?.pause()
  }

  return (
    <button
      className="ncard"
      onMouseEnter={enter}
      onMouseLeave={leave}
      onClick={() => onPromote(item.video_id)}
      title="Click to make this the main video"
    >
      <div className="ncard-media">
        {activated ? (
          <video
            ref={ref}
            src={videoUrl(item.video_id)}
            poster={thumbUrl(item.video_id)}
            preload="none"
            muted
            loop
            playsInline
          />
        ) : (
          <img src={thumbUrl(item.video_id)} alt="" loading="lazy" />
        )}
        {neighbor && (
          <span className="ncard-rank">#{neighbor.rank}</span>
        )}
        {neighbor && (
          <span className="ncard-sim">{neighbor.similarity.toFixed(3)}</span>
        )}
      </div>
      <div className="ncard-meta">
        <strong>{item.choreographer || '(no choreographer)'}</strong>
        <span>{item.song || item.title}</span>
        <span className="muted">{item.artist}</span>
      </div>
    </button>
  )
}
