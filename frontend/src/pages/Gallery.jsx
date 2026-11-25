import { useEffect, useRef, useState } from "react";
import { api, assetUrl } from "../api.js";
import { formatBytes, formatDate, STATUS_LABELS, useDebounced, useLoad, useNotice } from "../hooks.js";
import { Empty, ErrorNote, Modal, PageHead, StatusChip } from "../components/ui.jsx";

const PAGE = 24;

function AnnotationEditor({ image, onSaved }) {
  const notify = useNotice();
  const [categories, setCategories] = useState([]);
  const [result, setResult] = useState("NG");
  const [boxes, setBoxes] = useState([]);
  const [categoryId, setCategoryId] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [drawing, setDrawing] = useState(null);
  const start = useRef(null);

  useEffect(() => {
    let alive = true;
    Promise.all([api.categories(image.product_id), api.imageAnnotations(image.id)])
      .then(([cats, saved]) => {
        if (!alive) return;
        const defects = cats.filter((c) => !c.is_ok);
        setCategories(defects);
        setCategoryId(defects[0] ? String(defects[0].id) : "");
        if (saved.result) {
          setResult(saved.result);
          setBoxes(saved.annotations.map((b) => ({ ...b, category_id: String(b.category_id) })));
        }
      })
      .catch((err) => notify(err.message, "error"))
      .finally(() => alive && setLoading(false));
    return () => { alive = false; };
  }, [image.id, image.product_id, notify]);

  const point = (event) => {
    const rect = event.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)),
    };
  };
  const beginDraw = (event) => {
    if (result !== "NG" || !categoryId || loading || saving) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    start.current = point(event);
    setDrawing({ ...start.current, width: 0, height: 0 });
  };
  const moveDraw = (event) => {
    if (!start.current) return;
    const p = point(event);
    const x = Math.min(start.current.x, p.x);
    const y = Math.min(start.current.y, p.y);
    setDrawing({ x, y, width: Math.abs(p.x - start.current.x), height: Math.abs(p.y - start.current.y) });
  };
  const endDraw = (event) => {
    if (!start.current) return;
    const p = point(event);
    const x = Math.min(start.current.x, p.x);
    const y = Math.min(start.current.y, p.y);
    const width = Math.abs(p.x - start.current.x);
    const height = Math.abs(p.y - start.current.y);
    if (width >= 0.008 && height >= 0.008) {
      setBoxes((old) => [...old, { x, y, width, height, category_id: categoryId }]);
    }
    start.current = null;
    setDrawing(null);
  };
  const save = async () => {
    setSaving(true);
    try {
      const body = {
        result,
        annotations: result === "NG" ? boxes.map((b) => ({
          category_id: Number(b.category_id), x: b.x, y: b.y, width: b.width, height: b.height,
        })) : [],
      };
      const saved = await api.saveImageAnnotations(image.id, body);
      setBoxes(saved.annotations.map((b) => ({ ...b, category_id: String(b.category_id) })));
      notify("Annotations saved successfully");
      onSaved?.();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="annotation-editor">
      <div className="annotation-toolbar">
        <span className="muted">Draw a rectangle around each visible defect.</span>
        <span className="muted num">{image.width} × {image.height} px</span>
      </div>
      <div className="annotation-canvas">
        <img src={assetUrl(image.file_url)} alt={image.original_filename} draggable="false" />
        <svg viewBox="0 0 1 1" preserveAspectRatio="none"
          onPointerDown={beginDraw} onPointerMove={moveDraw} onPointerUp={endDraw}
          onPointerCancel={() => { start.current = null; setDrawing(null); }}
          aria-label="Image annotation drawing surface">
          {boxes.map((b, i) => (
            <g key={b.id ?? i}>
              <rect x={b.x} y={b.y} width={b.width} height={b.height} className="annotation-box" />
              <text x={b.x + 0.006} y={Math.max(0.025, b.y - 0.008)} className="annotation-number">{i + 1}</text>
            </g>
          ))}
          {drawing && <rect x={drawing.x} y={drawing.y} width={drawing.width} height={drawing.height} className="annotation-draft" />}
        </svg>
      </div>
      <div className="annotation-hint">{result === "NG" ? "Click and drag on the image to draw a defect box." : "This image is classified as OK. No defect boxes are needed."}</div>
      {loading ? <p className="muted">Loading annotation data…</p> : (
        <div className="annotation-controls">
          <label className="field">Image classification
            <select value={result} onChange={(e) => { setResult(e.target.value); if (e.target.value === "OK") setBoxes([]); }}>
              <option value="NG">NG — Defective</option>
              <option value="OK">OK — Good</option>
            </select>
          </label>
          {result === "NG" && <label className="field">Defect category for new boxes
            <select value={categoryId} onChange={(e) => setCategoryId(e.target.value)} disabled={!categories.length}>
              {categories.length === 0 && <option value="">No defect categories available</option>}
              {categories.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
          </label>}
          {result === "NG" && <div className="annotation-list">
            <b>Defect boxes ({boxes.length})</b>
            {boxes.map((b, i) => {
              const cat = categories.find((c) => String(c.id) === String(b.category_id));
              return <div className="annotation-row" key={b.id ?? i}>
                <span>{i + 1}. {cat?.name ?? "Defect"}</span>
                <button type="button" className="btn small danger" onClick={() => setBoxes((old) => old.filter((_, n) => n !== i))}>Remove</button>
              </div>;
            })}
            {boxes.length === 0 && <span className="muted">No boxes drawn yet.</span>}
          </div>}
          <button className="btn primary" onClick={save} disabled={saving || (result === "NG" && boxes.length === 0)}>
            {saving ? "Saving…" : "Save annotations"}
          </button>
        </div>
      )}
    </div>
  );
}

function Detail({ image, onClose, onChanged }) {
  const notify = useNotice();
  const [sample, setSample] = useState(image.sample_id ?? "");
  const patch = async (body) => {
    try {
      await api.updateImage(image.id, body);
      notify("Image updated");
      onChanged();
    } catch (err) {
      notify(err.message, "error");
    }
  };
  const remove = async () => {
    if (!window.confirm(`Delete ${image.original_filename}? The file is removed from disk and cannot be recovered.`)) return;
    try {
      await api.deleteImage(image.id);
      notify("Image deleted");
      onClose();
      onChanged();
    } catch (err) {
      notify(err.message, "error");
    }
  };

  return (
    <Modal label="Image annotation" onClose={onClose}>
      <div className="annotation-modal-head">
        <div><h2>Annotate image</h2><p className="muted">{image.original_filename}</p></div>
        <button className="btn" onClick={onClose}>Close</button>
      </div>
      <div className="modal-grid annotation-layout">
        <AnnotationEditor image={image} onSaved={onChanged} />
        <div className="stack annotation-details">
          <h2>Image details</h2>
          <dl>
            <dt>Dimensions</dt><dd className="num">{image.width} × {image.height} px</dd>
            <dt>Format</dt><dd>{image.format}</dd>
            <dt>File size</dt><dd>{formatBytes(image.file_size)}</dd>
            <dt>Uploaded</dt><dd>{formatDate(image.uploaded_at)}</dd>
            <dt>Label status</dt><dd><StatusChip status={image.label_status} /></dd>
          </dl>
          <label className="field">Sample ID
            <div className="actions" style={{ flexWrap: "nowrap" }}>
              <input style={{ flex: 1 }} value={sample} maxLength={100} onChange={(e) => setSample(e.target.value)} />
              <button type="button" className="btn" onClick={() => patch({ sample_id: sample.trim() || null })}>Save</button>
            </div>
          </label>
          <div className="actions"><button className="btn danger" onClick={remove}>Delete image</button></div>
        </div>
      </div>
    </Modal>
  );
}

export default function Gallery({ params }) {
  const products = useLoad(() => api.products(), []);
  const datasets = useLoad(() => api.datasets(), []);
  const [f, setF] = useState({ product_id: "", dataset_id: params.dataset ?? "", label_status: "", format: "", search: "", sort: "newest" });
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState(null);
  const search = useDebounced(f.search);

  useEffect(() => setPage(0), [f.product_id, f.dataset_id, f.label_status, f.format, search, f.sort]);

  const { data, error, loading, reload } = useLoad(
    () => api.images({ ...f, search, limit: PAGE, offset: page * PAGE }),
    [f.product_id, f.dataset_id, f.label_status, f.format, search, f.sort, page]
  );

  const set = (key) => (e) => setF({ ...f, [key]: e.target.value, ...(key === "product_id" ? { dataset_id: "" } : {}) });
  const datasetOptions = (datasets.data ?? []).filter((d) => !f.product_id || String(d.product_id) === String(f.product_id));
  const pages = data ? Math.max(1, Math.ceil(data.total / PAGE)) : 1;
  const current = data?.items.find((i) => i.id === selected);

  return (
    <div className="stack">
      <PageHead title="Image gallery">Browse uploaded images, draw defect bounding boxes, classify images as OK or NG, and manage image records.</PageHead>

      <section className="panel">
        <div className="filters">
          <select aria-label="Product" value={f.product_id} onChange={set("product_id")}>
            <option value="">All products</option>
            {products.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <select aria-label="Dataset" value={f.dataset_id} onChange={set("dataset_id")}>
            <option value="">All datasets</option>
            {datasetOptions.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
          <select aria-label="Label status" value={f.label_status} onChange={set("label_status")}>
            <option value="">Any label status</option>
            {Object.entries(STATUS_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
          <select aria-label="Format" value={f.format} onChange={set("format")}>
            <option value="">Any format</option>
            <option value="JPEG">JPEG</option><option value="PNG">PNG</option><option value="WEBP">WEBP</option>
          </select>
          <input aria-label="Search" type="search" placeholder="Search file name or sample ID" value={f.search} onChange={set("search")} />
          <select aria-label="Sort" value={f.sort} onChange={set("sort")}>
            <option value="newest">Newest first</option><option value="oldest">Oldest first</option>
            <option value="name">File name</option><option value="size">Largest first</option>
          </select>
        </div>

        <ErrorNote error={error} onRetry={reload} />
        {loading && !data && <p className="muted">Loading…</p>}
        {data && data.total === 0 && (
          <Empty title="No images match">Change the filters, or <a href="#/upload">upload images</a>.</Empty>
        )}
        {data && data.total > 0 && (
          <>
            <div className="gallery">
              {data.items.map((img) => (
                <button key={img.id} className="tile" onClick={() => setSelected(img.id)} aria-label={`Open ${img.original_filename}`}>
                  <img className="thumb" loading="lazy" src={assetUrl(img.thumbnail_url)} alt="" />
                  <span className="meta">
                    <b title={img.original_filename}>{img.original_filename}</b>
                    <span className="muted num">{img.width}×{img.height} · {formatBytes(img.file_size)}</span>
                    <StatusChip status={img.label_status} />
                  </span>
                </button>
              ))}
            </div>
            <div className="pager">
              <span className="muted num">{data.total} image{data.total === 1 ? "" : "s"}</span>
              <div className="actions">
                <button className="btn small" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
                <span className="num" style={{ alignSelf: "center" }}>Page {page + 1} of {pages}</span>
                <button className="btn small" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next</button>
              </div>
            </div>
          </>
        )}
      </section>

      {current && <Detail image={current} onClose={() => setSelected(null)} onChanged={reload} />}
    </div>
  );
}
