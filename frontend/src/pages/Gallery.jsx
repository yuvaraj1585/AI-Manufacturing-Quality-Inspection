import { useEffect, useState } from "react";
import { api, assetUrl } from "../api.js";
import { formatBytes, formatDate, STATUS_LABELS, useDebounced, useLoad, useNotice } from "../hooks.js";
import { Empty, ErrorNote, Modal, PageHead, StatusChip } from "../components/ui.jsx";

const PAGE = 24;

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
    <Modal label="Image details" onClose={onClose}>
      <div className="modal-grid">
        <img className="full" src={assetUrl(image.file_url)} alt={image.original_filename} />
        <div className="stack">
          <h2 style={{ wordBreak: "break-all" }}>{image.original_filename}</h2>
          <dl>
            <dt>Dimensions</dt><dd className="num">{image.width} × {image.height} px</dd>
            <dt>Format</dt><dd>{image.format}</dd>
            <dt>File size</dt><dd>{formatBytes(image.file_size)}</dd>
            <dt>Uploaded</dt><dd>{formatDate(image.uploaded_at)}</dd>
            <dt>Stored as</dt><dd>{image.stored_filename}</dd>
          </dl>
          <label className="field">Label status
            <select value={image.label_status} onChange={(e) => patch({ label_status: e.target.value })}>
              {Object.entries(STATUS_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
            </select>
          </label>
          <p className="muted" style={{ fontSize: "0.85rem" }}>Defect annotation arrives in a later stage; until then the status can be set by hand.</p>
          <label className="field">Sample ID
            <div className="actions" style={{ flexWrap: "nowrap" }}>
              <input style={{ flex: 1 }} value={sample} maxLength={100} onChange={(e) => setSample(e.target.value)} />
              <button type="button" className="btn" onClick={() => patch({ sample_id: sample.trim() || null })}>Save</button>
            </div>
          </label>
          <div className="actions">
            <button className="btn danger" onClick={remove}>Delete image</button>
            <button className="btn" onClick={onClose}>Close</button>
          </div>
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
      <PageHead title="Image gallery">Browse uploaded images. Select one to see its details, change its label status or delete it.</PageHead>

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
