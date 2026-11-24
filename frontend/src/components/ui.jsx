import { STATUS_LABELS } from "../hooks.js";

export function StatusChip({ status }) {
  return (
    <span className="chip">
      <i className={`c-${status}`} />
      {STATUS_LABELS[status] ?? status}
    </span>
  );
}

export function ErrorNote({ error, onRetry }) {
  if (!error) return null;
  return (
    <div className="note error" role="alert">
      {error.message}{" "}
      {onRetry && (
        <button className="btn small" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function Empty({ title, children }) {
  return (
    <div className="empty">
      <b>{title}</b>
      {children}
    </div>
  );
}

export function PageHead({ title, children, actions }) {
  return (
    <div className="page-head">
      <div>
        <h1>{title}</h1>
        {children && <p>{children}</p>}
      </div>
      {actions}
    </div>
  );
}

export function Modal({ onClose, children, label }) {
  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={label}>
        {children}
      </div>
    </div>
  );
}

// The memorable element: one segmented gauge showing how far a set of images has been labelled.
export function LabelStrip({ counts }) {
  const keys = ["labelled", "needs_review", "unlabelled"];
  const total = keys.reduce((s, k) => s + (counts?.[k] ?? 0), 0);
  return (
    <div>
      <div className="strip" role="img" aria-label={`${counts?.labelled ?? 0} of ${total} images labelled`}>
        {total > 0 &&
          keys.map((k) => (counts[k] ? <div key={k} className={`c-${k}`} style={{ flexGrow: counts[k] }} /> : null))}
      </div>
      <div className="strip-key">
        {keys.map((k) => (
          <span key={k}>
            <i className={`swatch c-${k}`} />
            {STATUS_LABELS[k]} <b className="num">{counts?.[k] ?? 0}</b>
          </span>
        ))}
      </div>
    </div>
  );
}

export function BarList({ rows }) {
  const max = Math.max(1, ...rows.map((r) => r.value));
  return (
    <div className="bars">
      {rows.map((r) => (
        <div className="bar-row" key={r.label}>
          <span>{r.label}</span>
          <div className="bar">
            <div style={{ width: `${(r.value / max) * 100}%` }} />
          </div>
          <b className="num">{r.value}</b>
        </div>
      ))}
    </div>
  );
}
