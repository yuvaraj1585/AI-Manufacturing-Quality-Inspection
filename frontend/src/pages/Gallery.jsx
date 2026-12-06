import { useEffect, useRef, useState } from "react";
import { api, assetUrl } from "../api.js";
import { formatBytes, formatDate, navigate, STATUS_LABELS, useDebounced, useLoad, useNotice } from "../hooks.js";
import { CheckCircleIcon, CloseIcon, TrashIcon, UploadIcon } from "../components/Icons.jsx";
import { ConfirmModal, Empty, ErrorNote, LoadingBlock, Modal, PageHead, StatusChip } from "../components/ui.jsx";

const PAGE = 24;
const MIN_BOX = 0.01;
const HANDLES = ["nw", "n", "ne", "w", "e", "sw", "s", "se"];

const clamp01 = (v) => Math.max(0, Math.min(1, v));
const round6 = (v) => Math.round(v * 1e6) / 1e6;

function normalizeBoxForSave(b) {
  const x = round6(clamp01(b.x));
  const y = round6(clamp01(b.y));
  const width = round6(Math.max(0.0001, Math.min(1 - x, b.width)));
  const height = round6(Math.max(0.0001, Math.min(1 - y, b.height)));
  return { category_id: Number(b.category_id), x, y, width, height };
}

function AnnotationEditor({ image, onSaved }) {
  const notify = useNotice();
  const [categories, setCategories] = useState([]);
  const [result, setResult] = useState("NG");
  const [boxes, setBoxes] = useState([]);
  const [categoryId, setCategoryId] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);
  const [drawing, setDrawing] = useState(null);
  const overlayRef = useRef(null);
  const interactionRef = useRef(null);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setError(null);
    setBoxes([]);
    setResult("NG");
    setSelectedIndex(null);
    setDrawing(null);
    interactionRef.current = null;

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
      .catch((err) => {
        if (!alive) return;
        setError(err.message);
        notify(err.message, "error");
      })
      .finally(() => alive && setLoading(false));
    return () => { alive = false; };
  }, [image.id, image.product_id, notify]);

  const removeBox = (index) => {
    setBoxes((old) => old.filter((_, n) => n !== index));
    setSelectedIndex((sel) => {
      if (sel === null) return null;
      if (sel === index) return null;
      return sel > index ? sel - 1 : sel;
    });
  };

  useEffect(() => {
    const onKeyDown = (e) => {
      if (selectedIndex === null || result !== "NG" || saving || loading) return;
      const tag = e.target?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        removeBox(selectedIndex);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [selectedIndex, result, saving, loading]);

  const getPoint = (clientX, clientY) => {
    const rect = overlayRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
    return {
      x: clamp01((clientX - rect.left) / rect.width),
      y: clamp01((clientY - rect.top) / rect.height),
    };
  };

  const beginDraw = (event) => {
    if (result !== "NG" || !categoryId || loading || saving) return;
    if (event.button !== undefined && event.button !== 0) return;
    event.preventDefault();
    setSelectedIndex(null);
    overlayRef.current?.setPointerCapture?.(event.pointerId);
    const p = getPoint(event.clientX, event.clientY);
    interactionRef.current = { type: "draw", start: p };
    setDrawing({ x: p.x, y: p.y, width: 0, height: 0 });
  };

  const beginMove = (event, index) => {
    event.stopPropagation();
    if (result !== "NG" || loading || saving) return;
    if (event.button !== undefined && event.button !== 0) return;
    event.preventDefault();
    setSelectedIndex(index);
    overlayRef.current?.setPointerCapture?.(event.pointerId);
    const p = getPoint(event.clientX, event.clientY);
    interactionRef.current = { type: "move", index, start: p, orig: { ...boxes[index] } };
  };

  const beginResize = (event, index, handle) => {
    event.stopPropagation();
    if (result !== "NG" || loading || saving) return;
    if (event.button !== undefined && event.button !== 0) return;
    event.preventDefault();
    setSelectedIndex(index);
    overlayRef.current?.setPointerCapture?.(event.pointerId);
    const p = getPoint(event.clientX, event.clientY);
    interactionRef.current = { type: "resize", index, handle, start: p, orig: { ...boxes[index] } };
  };

  const onPointerMove = (event) => {
    const active = interactionRef.current;
    if (!active) return;
    const p = getPoint(event.clientX, event.clientY);

    if (active.type === "draw") {
      const x = Math.min(active.start.x, p.x);
      const y = Math.min(active.start.y, p.y);
      setDrawing({ x, y, width: Math.abs(p.x - active.start.x), height: Math.abs(p.y - active.start.y) });
      return;
    }

    if (active.type === "move") {
      const dx = p.x - active.start.x;
      const dy = p.y - active.start.y;
      const { orig, index } = active;
      const x = Math.max(0, Math.min(1 - orig.width, orig.x + dx));
      const y = Math.max(0, Math.min(1 - orig.height, orig.y + dy));
      setBoxes((old) => old.map((b, i) => (i === index ? { ...b, x, y } : b)));
      return;
    }

    if (active.type === "resize") {
      const { orig, index, handle } = active;
      let left = orig.x;
      let top = orig.y;
      let right = orig.x + orig.width;
      let bottom = orig.y + orig.height;

      if (handle.includes("w")) left = Math.max(0, Math.min(right - MIN_BOX, p.x));
      if (handle.includes("e")) right = Math.min(1, Math.max(left + MIN_BOX, p.x));
      if (handle.includes("n")) top = Math.max(0, Math.min(bottom - MIN_BOX, p.y));
      if (handle.includes("s")) bottom = Math.min(1, Math.max(top + MIN_BOX, p.y));

      const next = { x: left, y: top, width: right - left, height: bottom - top };
      setBoxes((old) => old.map((b, i) => (i === index ? { ...b, ...next } : b)));
    }
  };

  const endInteraction = (event) => {
    const active = interactionRef.current;
    if (!active) return;
    if (active.type === "draw") {
      const p = getPoint(event.clientX, event.clientY);
      const x = Math.min(active.start.x, p.x);
      const y = Math.min(active.start.y, p.y);
      const width = Math.abs(p.x - active.start.x);
      const height = Math.abs(p.y - active.start.y);
      if (width >= MIN_BOX && height >= MIN_BOX) {
        setBoxes((old) => {
          const next = [...old, { x, y, width, height, category_id: categoryId }];
          setSelectedIndex(next.length - 1);
          return next;
        });
      }
      setDrawing(null);
    }
    interactionRef.current = null;
  };

  const cancelInteraction = () => {
    interactionRef.current = null;
    setDrawing(null);
  };

  const updateBoxCategory = (index, newCategoryId) => {
    setBoxes((old) => old.map((b, i) => (i === index ? { ...b, category_id: String(newCategoryId) } : b)));
  };

  const clearBoxes = () => {
    setBoxes([]);
    setSelectedIndex(null);
  };

  const save = async () => {
    if (saving || loading) return;
    setError(null);
    if (result === "NG" && boxes.length === 0) {
      const msg = "An NG image must have at least one defect bounding box.";
      setError(msg);
      notify(msg, "error");
      return;
    }
    const invalidBox = boxes.find((b) => !b.category_id || Number(b.category_id) <= 0);
    if (result === "NG" && invalidBox) {
      const msg = "Every defect box must have a valid defect category.";
      setError(msg);
      notify(msg, "error");
      return;
    }

    setSaving(true);
    try {
      const body = {
        result,
        annotations: result === "NG" ? boxes.map(normalizeBoxForSave) : [],
      };
      const saved = await api.saveImageAnnotations(image.id, body);
      setResult(saved.result ?? result);
      setBoxes(saved.annotations.map((b) => ({ ...b, category_id: String(b.category_id) })));
      setSelectedIndex(null);
      notify("Annotations saved successfully");
      onSaved?.();
    } catch (err) {
      setError(err.message);
      notify(err.message, "error");
    } finally {
      setSaving(false);
    }
  };

  const selectedBox = selectedIndex !== null ? boxes[selectedIndex] : null;

  return (
    <div className="annotation-editor">
      <div className="annotation-toolbar">
        <span className="muted">Draw boxes on empty space, drag boxes to move, or drag handles to resize.</span>
        <span className="chip num">{image.width} × {image.height} px</span>
      </div>
      <div className="annotation-canvas">
        <img src={assetUrl(image.file_url)} alt={image.original_filename} draggable="false" />
        <div
          ref={overlayRef}
          className={`annotation-overlay ${result === "OK" ? "is-ok" : ""}`}
          onPointerDown={beginDraw}
          onPointerMove={onPointerMove}
          onPointerUp={endInteraction}
          onPointerCancel={cancelInteraction}
          aria-label="Image annotation drawing surface"
        >
          {boxes.map((b, i) => {
            const isSelected = i === selectedIndex;
            const cat = categories.find((c) => String(c.id) === String(b.category_id));
            const tagInside = b.y < 0.06;
            return (
              <div
                key={b.id ?? `box-${i}`}
                className={`annotation-box-el ${isSelected ? "selected" : ""}`}
                style={{
                  left: `${b.x * 100}%`,
                  top: `${b.y * 100}%`,
                  width: `${b.width * 100}%`,
                  height: `${b.height * 100}%`,
                }}
                onPointerDown={(e) => beginMove(e, i)}
                data-box-index={i}
              >
                <span className={`annotation-box-tag ${tagInside ? "inside" : ""}`}>
                  {i + 1}. {cat?.name ?? b.category_name ?? "Defect"}
                </span>
                {isSelected && HANDLES.map((h) => (
                  <div
                    key={h}
                    className={`annotation-handle ${h}`}
                    data-handle={h}
                    onPointerDown={(e) => beginResize(e, i, h)}
                  />
                ))}
              </div>
            );
          })}
          {drawing && (
            <div
              className="annotation-draft-el"
              style={{
                left: `${drawing.x * 100}%`,
                top: `${drawing.y * 100}%`,
                width: `${drawing.width * 100}%`,
                height: `${drawing.height * 100}%`,
              }}
            />
          )}
        </div>
      </div>
      <div className="annotation-hint">
        {result === "NG"
          ? "Click and drag to draw a box. Click a box to select, move, or resize using the 8 handles."
          : "This image is classified as OK. No defect boxes are needed."}
      </div>
      {error && <div className="note error" role="alert" style={{ marginBottom: 12 }}>{error}</div>}
      {loading ? <LoadingBlock text="Loading annotation data…" /> : (
        <div className="annotation-controls">
          <label className="field">Image classification
            <select
              value={result}
              onChange={(e) => {
                const nextResult = e.target.value;
                setResult(nextResult);
                setError(null);
                if (nextResult === "OK") {
                  setBoxes([]);
                  setSelectedIndex(null);
                }
              }}
            >
              <option value="NG">NG — Defective</option>
              <option value="OK">OK — Good</option>
            </select>
          </label>
          {result === "NG" && categories.length === 0 && (
            <div className="note warn">
              No defect categories exist for this product yet.{" "}
              <button type="button" className="btn small" onClick={() => navigate("products")}>
                Add defect categories
              </button>
            </div>
          )}
          {result === "NG" && (
            <label className="field">
              {selectedBox ? `Selected box #${selectedIndex + 1} defect category` : "Defect category for new boxes"}
              <select
                value={selectedBox ? String(selectedBox.category_id) : categoryId}
                onChange={(e) => {
                  if (selectedBox) {
                    updateBoxCategory(selectedIndex, e.target.value);
                  } else {
                    setCategoryId(e.target.value);
                  }
                }}
                disabled={!categories.length}
              >
                {categories.length === 0 && <option value="">No defect categories available</option>}
                {categories.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
              </select>
            </label>
          )}
          {result === "NG" && (
            <div className="annotation-list">
              <div className="annotation-list-head">
                <b>Defect boxes ({boxes.length})</b>
                {boxes.length > 0 && (
                  <button type="button" className="btn small" onClick={clearBoxes} disabled={saving}>
                    Clear all
                  </button>
                )}
              </div>
              {boxes.map((b, i) => (
                <div
                  className={`annotation-row ${i === selectedIndex ? "selected" : ""}`}
                  key={b.id ?? `row-${i}`}
                  onClick={() => setSelectedIndex(i)}
                >
                  <span className="num">{i + 1}.</span>
                  <select
                    aria-label={`Box ${i + 1} category`}
                    value={String(b.category_id)}
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) => updateBoxCategory(i, e.target.value)}
                    disabled={!categories.length}
                  >
                    {categories.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                  </select>
                  <button
                    type="button"
                    className="btn small danger"
                    onClick={(e) => { e.stopPropagation(); removeBox(i); }}
                  >
                    Remove
                  </button>
                </div>
              ))}
              {boxes.length === 0 && <span className="muted">No boxes drawn yet.</span>}
            </div>
          )}
          <div className="annotation-actions">
            {selectedBox && result === "NG" && (
              <button
                type="button"
                className="btn danger"
                onClick={() => removeBox(selectedIndex)}
                disabled={saving}
              >
                <TrashIcon size={14} /> Delete selected
              </button>
            )}
            <button
              type="button"
              className="btn primary"
              onClick={save}
              disabled={saving || (result === "NG" && boxes.length === 0)}
            >
              <CheckCircleIcon size={15} /> {saving ? "Saving…" : "Save annotations"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function FilesystemDetail({ image, onClose }) {
  return (
    <Modal label="Filesystem dataset image" onClose={onClose}>
      <div className="annotation-modal-head">
        <div>
          <h2>{image.original_filename}</h2>
          <p className="muted">
            {image.product_name} · {image.dataset_name}
          </p>
        </div>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
          <CloseIcon size={16} />
        </button>
      </div>
      <div className="modal-grid annotation-layout">
        <div className="annotation-canvas" style={{ display: "grid", placeItems: "center", minHeight: 320 }}>
          <img
            src={assetUrl(image.file_url)}
            alt={image.original_filename}
            style={{ maxHeight: 540, width: "auto", maxWidth: "100%", margin: "0 auto" }}
          />
        </div>
        <div className="stack annotation-details">
          <h3>Image details</h3>
          <dl>
            <dt>Source</dt><dd><span className="chip ok">Filesystem · Read-only</span></dd>
            <dt>Split</dt><dd><span className="chip">{image.split}</span></dd>
            <dt>Class folder</dt>
            <dd>
              <span className={`chip ${image.label_result === "OK" ? "ok" : "ng"}`}>
                {image.class_label} ({image.label_result})
              </span>
            </dd>
            <dt>Dimensions</dt><dd className="num">{image.width} × {image.height} px</dd>
            <dt>Format</dt><dd>{image.format}</dd>
            <dt>File size</dt><dd>{formatBytes(image.file_size)}</dd>
            <dt>Modified</dt><dd>{formatDate(image.uploaded_at)}</dd>
            <dt>Dataset ref</dt><dd><code>{image.stored_filename}</code></dd>
          </dl>
          <div className="note">
            This image belongs to a pre-split filesystem dataset and is kept read-only so training/validation/test splits remain intact.
          </div>
        </div>
      </div>
    </Modal>
  );
}

function Detail({ image, onClose, onChanged }) {
  const notify = useNotice();
  const [sample, setSample] = useState(image.sample_id ?? "");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);

  if (image.source_type === "filesystem" || image.read_only) {
    return <FilesystemDetail image={image} onClose={onClose} />;
  }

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
    setDeleting(true);
    try {
      await api.deleteImage(image.id);
      notify("Image deleted");
      setConfirmDelete(false);
      onClose();
      onChanged();
    } catch (err) {
      notify(err.message, "error");
      setConfirmDelete(false);
    } finally {
      setDeleting(false);
    }
  };

  return (
    <Modal label="Image annotation" onClose={onClose}>
      <div className="annotation-modal-head">
        <div>
          <h2>Annotate image</h2>
          <p className="muted">{image.original_filename}</p>
        </div>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
          <CloseIcon size={16} />
        </button>
      </div>
      <div className="modal-grid annotation-layout">
        <AnnotationEditor image={image} onSaved={onChanged} />
        <div className="stack annotation-details">
          <h3>Image details</h3>
          <dl>
            <dt>Source</dt><dd><span className="chip">Uploaded</span></dd>
            <dt>Dimensions</dt><dd className="num">{image.width} × {image.height} px</dd>
            <dt>Format</dt><dd>{image.format}</dd>
            <dt>File size</dt><dd>{formatBytes(image.file_size)}</dd>
            <dt>Uploaded</dt><dd>{formatDate(image.uploaded_at)}</dd>
            <dt>Label status</dt><dd><StatusChip status={image.label_status} /></dd>
          </dl>
          <label className="field">Sample ID
            <div className="actions" style={{ flexWrap: "nowrap" }}>
              <input style={{ flex: 1 }} value={sample} maxLength={100} placeholder="Optional part ID" onChange={(e) => setSample(e.target.value)} />
              <button type="button" className="btn" onClick={() => patch({ sample_id: sample.trim() || null })}>Save</button>
            </div>
          </label>
          <div className="actions" style={{ paddingTop: 6, borderTop: "1px solid var(--line)" }}>
            <button className="btn danger" style={{ width: "100%" }} onClick={() => setConfirmDelete(true)}>
              <TrashIcon size={14} /> Delete image
            </button>
          </div>
        </div>
      </div>

      <ConfirmModal
        open={confirmDelete}
        title="Delete uploaded image"
        message={`Delete "${image.original_filename}"? The file is removed from disk and cannot be recovered.`}
        confirmLabel="Delete image"
        busy={deleting}
        onConfirm={remove}
        onCancel={() => setConfirmDelete(false)}
      />
    </Modal>
  );
}

export default function Gallery({ params }) {
  const products = useLoad(() => api.products(), []);
  const datasets = useLoad(() => api.datasets(), []);
  const [f, setF] = useState({
    product_id: "",
    dataset_id: params.dataset ?? "",
    source_type: "",
    split: "",
    class_label: "",
    label_status: "",
    format: "",
    search: "",
    sort: "newest",
  });
  const [selectedUid, setSelectedUid] = useState(null);
  const [page, setPage] = useState(0);
  const search = useDebounced(f.search);

  useEffect(() => setPage(0), [f.product_id, f.dataset_id, f.source_type, f.split, f.class_label, f.label_status, f.format, search, f.sort]);

  const { data, error, loading, reload } = useLoad(
    () => api.images({ ...f, search, limit: PAGE, offset: page * PAGE }),
    [f.product_id, f.dataset_id, f.source_type, f.split, f.class_label, f.label_status, f.format, search, f.sort, page]
  );

  const set = (key) => (e) => setF({ ...f, [key]: e.target.value, ...(key === "product_id" ? { dataset_id: "" } : {}) });
  const datasetOptions = (datasets.data ?? []).filter((d) => !f.product_id || String(d.product_id) === String(f.product_id));

  // Discover available class names from registered filesystem datasets
  const classOptions = Array.from(
    new Set(
      datasetOptions.flatMap((d) => (d.class_counts ? Object.keys(d.class_counts) : []))
    )
  ).sort();

  const pages = data ? Math.max(1, Math.ceil(data.total / PAGE)) : 1;
  const current = data?.items.find((i) => (i.uid ?? String(i.id)) === selectedUid);

  return (
    <div className="stack">
      <PageHead
        title="Image gallery"
        actions={
          <button className="btn primary" onClick={() => navigate("upload", f.dataset_id ? { dataset: f.dataset_id } : {})}>
            <UploadIcon size={15} /> Upload images
          </button>
        }
      >
        Browse images across both uploaded datasets and registered filesystem splits (<code>train</code> / <code>val</code> / <code>test</code>), annotate defects, and inspect image metadata.
      </PageHead>

      <section className="panel">
        <div className="filters">
          <select aria-label="Product" value={f.product_id} onChange={set("product_id")}>
            <option value="">All products</option>
            {products.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <select aria-label="Dataset" value={f.dataset_id} onChange={set("dataset_id")}>
            <option value="">All datasets</option>
            {datasetOptions.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} ({d.image_count.toLocaleString()})
              </option>
            ))}
          </select>
          <select aria-label="Source" value={f.source_type} onChange={set("source_type")}>
            <option value="">All sources</option>
            <option value="filesystem">Filesystem</option>
            <option value="uploaded">Uploaded</option>
          </select>
          <select aria-label="Split" value={f.split} onChange={set("split")}>
            <option value="">All splits</option>
            <option value="train">Train</option>
            <option value="val">Validation</option>
            <option value="test">Test</option>
          </select>
          <select aria-label="Class label" value={f.class_label} onChange={set("class_label")}>
            <option value="">All classes</option>
            {classOptions.map((c) => <option key={c} value={c}>{c}</option>)}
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
        {loading && !data && <LoadingBlock text="Loading images…" />}
        {data && data.total === 0 && (
          <Empty title="No images match">Change the filters, or <a href="#/upload">upload images</a>.</Empty>
        )}
        {data && data.total > 0 && (
          <>
            <div className="gallery">
              {data.items.map((img) => {
                const key = img.uid ?? String(img.id);
                const isFs = img.source_type === "filesystem";
                return (
                  <button key={key} className="tile" onClick={() => setSelectedUid(key)} aria-label={`Open ${img.original_filename}`}>
                    <img className="thumb" loading="lazy" src={assetUrl(img.thumbnail_url)} alt="" />
                    <span className="meta">
                      <b title={img.original_filename}>{img.original_filename}</b>
                      <span className="muted num" style={{ fontSize: "0.78rem" }}>{img.width}×{img.height} · {formatBytes(img.file_size)}</span>
                      <div className="chips">
                        {isFs ? (
                          <>
                            <span className="chip">{img.split}</span>
                            <span className={`chip ${img.label_result === "OK" ? "ok" : "ng"}`}>{img.class_label}</span>
                          </>
                        ) : (
                          <StatusChip status={img.label_status} />
                        )}
                      </div>
                    </span>
                  </button>
                );
              })}
            </div>
            <div className="pager">
              <span className="muted num">{data.total.toLocaleString()} image{data.total === 1 ? "" : "s"}</span>
              <div className="actions">
                <button className="btn small" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
                <span className="num" style={{ alignSelf: "center", fontSize: "0.86rem" }}>Page {page + 1} of {pages}</span>
                <button className="btn small" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next</button>
              </div>
            </div>
          </>
        )}
      </section>

      {current && <Detail image={current} onClose={() => setSelectedUid(null)} onChanged={reload} />}
    </div>
  );
}
