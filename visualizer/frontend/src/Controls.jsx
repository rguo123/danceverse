export default function Controls({
  methods,
  method,
  onMethod,
  params,
  onParams,
  colorOptions,
  colorField,
  onColorField,
  query,
  onQuery,
  matchCount,
  status,
  stats,
}) {
  const p = params[method] || {}
  const set = (key) => (e) =>
    onParams(method, { ...p, [key]: Number(e.target.value) })

  return (
    <header className="topbar">
      <div className="brand">
        <span className="dot" />
        danceverse
        <span className="muted"> embedding explorer</span>
      </div>

      <div className="group">
        <div className="seg">
          {methods.map((m) => (
            <button
              key={m}
              className={m === method ? 'on' : ''}
              onClick={() => onMethod(m)}
            >
              {m === 'tsne' ? 't-SNE' : 'UMAP'}
            </button>
          ))}
        </div>
      </div>

      <div className="group params">
        {method === 'tsne' ? (
          <label>
            perplexity
            <input
              type="number"
              min="2"
              max="200"
              step="1"
              value={p.perplexity ?? 30}
              onChange={set('perplexity')}
            />
          </label>
        ) : (
          <>
            <label>
              n_neighbors
              <input
                type="number"
                min="2"
                max="200"
                step="1"
                value={p.n_neighbors ?? 15}
                onChange={set('n_neighbors')}
              />
            </label>
            <label>
              min_dist
              <input
                type="number"
                min="0"
                max="0.99"
                step="0.05"
                value={p.min_dist ?? 0.1}
                onChange={set('min_dist')}
              />
            </label>
          </>
        )}
      </div>

      <div className="group">
        <label>
          colour by
          <select value={colorField} onChange={(e) => onColorField(e.target.value)}>
            <optgroup label="categorical">
              {colorOptions
                .filter((o) => o.kind === 'categorical')
                .map((o) => (
                  <option key={o.field} value={o.field}>
                    {o.field} ({o.n_unique})
                  </option>
                ))}
            </optgroup>
            <optgroup label="numeric">
              {colorOptions
                .filter((o) => o.kind === 'numeric')
                .map((o) => (
                  <option key={o.field} value={o.field}>
                    {o.field}
                  </option>
                ))}
            </optgroup>
          </select>
        </label>
      </div>

      <div className="group grow">
        <input
          className="search"
          type="search"
          placeholder="search title / choreographer / song / artist…"
          value={query}
          onChange={(e) => onQuery(e.target.value)}
        />
        {query && (
          <span className="muted small">{matchCount} match{matchCount === 1 ? '' : 'es'}</span>
        )}
      </div>

      <div className="status">
        {status ? (
          <span className="working">{status}</span>
        ) : (
          <span className="muted small">
            {stats ? `${stats.embeddings} pts · ${stats.dims}d` : ''}
          </span>
        )}
      </div>
    </header>
  )
}
