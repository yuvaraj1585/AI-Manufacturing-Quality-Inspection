import { useEffect } from "react";
import { STATUS_LABELS } from "../hooks.js";

export function StatusChip({ status }) {
  const cls = status === "labelled" ? "ok" : status === "needs_review" ? "warn" : "";
  return (
    <span className={`chip ${cls}`}>
      <i className={`c-${status}`} />
      {STATUS_LABELS[status] ?? status}
    </span>
  );
}

export function StatCard({ label, value, sub, icon: IconComponent, tone }) {
  return (
    <div className={`figure ${tone ? `tone-${tone}` : ""}`}>
      <div className="figure-top">
        <span>{label}</span>
        {IconComponent && (
          <span className="figure-icon">
            <IconComponent size={16} />
          </span>
        )}
      </div>
      <b className="num">{value}</b>
      {sub && <span className="figure-sub">{sub}</span>}
    </div>
  );
}

export function ErrorNote({ error, onRetry }) {
  if (!error) return null;
  return (
    <div className="note error" role="alert">
      {error.message}{" "}
      {onRetry && (
        <button className="btn small" onClick={onRetry} style={{ marginLeft: 8 }}>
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

export function LoadingBlock({ text = "Loading…" }) {
  return (
    <div className="loading-row" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      <span className="muted">{text}</span>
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

export function Modal({ onClose, children, label, size }) {
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") onClose?.();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div
        className={`modal ${size === "sm" ? "modal-sm" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-label={label}
      >
        {children}
      </div>
    </div>
  );
}

export function ConfirmModal({
  open,
  title,
  message,
  confirmLabel = "Confirm",
  cancelLabel = "Cancel",
  tone = "danger",
  busy = false,
  onConfirm,
  onCancel,
}) {
  if (!open) return null;
  return (
    <Modal label={title} onClose={busy ? () => {} : onCancel} size="sm">
      <div className="stack" style={{ gap: 14 }}>
        <h2>{title}</h2>
        <p className="muted" style={{ fontSize: "0.92rem", lineHeight: 1.55 }}>{message}</p>
        <div className="actions" style={{ justifyContent: "flex-end", marginTop: 4 }}>
          <button type="button" className="btn" disabled={busy} onClick={onCancel}>
            {cancelLabel}
          </button>
          <button
            type="button"
            className={`btn ${tone === "danger" ? "danger-solid" : "primary"}`}
            disabled={busy}
            onClick={onConfirm}
          >
            {busy ? "Working…" : confirmLabel}
          </button>
        </div>
      </div>
    </Modal>
  );
}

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

export function SplitStrip({ splits }) {
  const segments = [
    { key: "train", label: "Train", color: "var(--gauge)" },
    { key: "val", label: "Validation", color: "var(--review)" },
    { key: "test", label: "Test", color: "var(--ok)" },
  ];
  const total = segments.reduce((sum, s) => sum + (splits?.[s.key] ?? 0), 0);
  return (
    <div>
      <div className="strip" role="img" aria-label={`Train ${splits?.train ?? 0}, Val ${splits?.val ?? 0}, Test ${splits?.test ?? 0}`}>
        {total > 0 &&
          segments.map((s) =>
            splits?.[s.key] ? (
              <div key={s.key} style={{ flexGrow: splits[s.key], background: s.color }} />
            ) : null
          )}
      </div>
      <div className="strip-key">
        {segments.map((s) => {
          const val = splits?.[s.key] ?? 0;
          const pct = total > 0 ? ((val / total) * 100).toFixed(1) : "0.0";
          return (
            <span key={s.key}>
              <i className="swatch" style={{ background: s.color }} />
              {s.label} <b className="num">{val.toLocaleString()}</b>{" "}
              <small className="muted num">({pct}%)</small>
            </span>
          );
        })}
      </div>
    </div>
  );
}

export function RatioBar({ items }) {
  const total = items.reduce((s, it) => s + (it.value || 0), 0);
  return (
    <div>
      <div className="strip" role="img" aria-label={items.map((i) => `${i.label}: ${i.value}`).join(", ")}>
        {total > 0 &&
          items.map((it) =>
            it.value > 0 ? (
              <div key={it.label} style={{ flexGrow: it.value, background: it.color || "var(--gauge)" }} />
            ) : null
          )}
      </div>
      <div className="strip-key">
        {items.map((it) => {
          const pct = total > 0 ? ((it.value / total) * 100).toFixed(1) : "0.0";
          return (
            <span key={it.label}>
              <i className="swatch" style={{ background: it.color || "var(--gauge)" }} />
              {it.label} <b className="num">{(it.value ?? 0).toLocaleString()}</b>{" "}
              <small className="muted num">({pct}%)</small>
            </span>
          );
        })}
      </div>
    </div>
  );
}

export function BarList({ rows, suffix = "" }) {
  const max = Math.max(1, ...rows.map((r) => r.value));
  return (
    <div className="bars">
      {rows.map((r) => (
        <div className="bar-row" key={r.label}>
          <span title={r.label}>{r.label}</span>
          <div className="bar">
            <div
              style={{
                width: `${(r.value / max) * 100}%`,
                background: r.color || undefined,
              }}
            />
          </div>
          <b className="num">
            {typeof r.value === "number" ? r.value.toLocaleString() : r.value}
            {suffix}
          </b>
        </div>
      ))}
    </div>
  );
}

export function LineChart({
  data,
  xKey = "epoch",
  series = [],
  height = 210,
  yFormat = (v) => v.toFixed(2),
  xLabel = "Epoch",
  yMin: fixedMin,
  yMax: fixedMax,
}) {
  if (!data || data.length === 0) {
    return <p className="muted">No data points recorded yet.</p>;
  }

  const width = 560;
  const pad = { top: 14, right: 16, bottom: 28, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const allVals = [];
  for (const row of data) {
    for (const s of series) {
      const v = row[s.key];
      if (typeof v === "number" && Number.isFinite(v)) allVals.push(v);
    }
  }
  if (allVals.length === 0) {
    return <p className="muted">No numeric metrics available for chart.</p>;
  }

  let minY = fixedMin !== undefined ? fixedMin : Math.min(...allVals);
  let maxY = fixedMax !== undefined ? fixedMax : Math.max(...allVals);
  if (minY === maxY) {
    minY = Math.max(0, minY - 0.1);
    maxY = maxY + 0.1;
  }
  const spanY = maxY - minY || 1;

  const xCount = data.length;
  const xPos = (idx) => pad.left + (xCount === 1 ? plotW / 2 : (idx / (xCount - 1)) * plotW);
  const yPos = (val) => pad.top + plotH - ((val - minY) / spanY) * plotH;

  const yTicks = [minY, minY + spanY * 0.5, maxY];

  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} className="svg-chart" role="img" aria-label={series.map((s) => s.label).join(" vs ")}>
        {yTicks.map((t, i) => {
          const y = yPos(t);
          return (
            <g key={i}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="var(--line)" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fontSize="11" fill="var(--muted)">
                {yFormat(t)}
              </text>
            </g>
          );
        })}

        {series.map((s) => {
          const pts = data
            .map((row, idx) => {
              const v = row[s.key];
              if (typeof v !== "number" || !Number.isFinite(v)) return null;
              return { x: xPos(idx), y: yPos(v), v, label: row[xKey] };
            })
            .filter(Boolean);
          if (pts.length === 0) return null;
          const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
          return (
            <g key={s.key}>
              <path d={d} fill="none" stroke={s.color} strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" />
              {pts.map((p, idx) => (
                <circle key={idx} cx={p.x} cy={p.y} r="3.2" fill={s.color}>
                  <title>{`${s.label} (${xLabel} ${p.label}): ${yFormat(p.v)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}

        {data.map((row, idx) => {
          const step = Math.max(1, Math.ceil(data.length / 6));
          if (idx !== 0 && idx !== data.length - 1 && idx % step !== 0) return null;
          return (
            <text key={idx} x={xPos(idx)} y={height - 6} textAnchor="middle" fontSize="11" fill="var(--muted)">
              {row[xKey]}
            </text>
          );
        })}
      </svg>

      <div className="strip-key" style={{ marginTop: 6 }}>
        {series.map((s) => (
          <span key={s.key}>
            <i className="swatch" style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </div>
    </div>
  );
}

export function ConfusionMatrixTable({ matrix }) {
  if (!matrix || !Array.isArray(matrix.labels) || !Array.isArray(matrix.values)) return null;
  const { labels, values } = matrix;
  const maxVal = Math.max(1, ...values.flat());
  return (
    <div className="table-wrap">
      <table className="cm-table">
        <thead>
          <tr>
            <th>Actual \ Predicted</th>
            {labels.map((lbl) => (
              <th key={lbl} className="right">{lbl}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {labels.map((actual, r) => (
            <tr key={actual}>
              <td><b>{actual}</b></td>
              {labels.map((pred, c) => {
                const count = values[r]?.[c] ?? 0;
                const isDiag = r === c;
                const intensity = Math.max(0.08, (count / maxVal) * 0.32);
                const bg = count === 0
                  ? undefined
                  : isDiag
                    ? `rgba(22, 163, 74, ${intensity})`
                    : `rgba(220, 38, 38, ${intensity})`;
                return (
                  <td key={pred} className="right num" style={{ background: bg, fontWeight: isDiag ? 700 : 500 }}>
                    {count}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
