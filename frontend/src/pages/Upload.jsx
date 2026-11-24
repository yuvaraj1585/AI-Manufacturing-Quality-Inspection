import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api.js";
import { formatBytes, navigate, useLoad, useNotice } from "../hooks.js";
import { ErrorNote, PageHead } from "../components/ui.jsx";

const ALLOWED = [".jpg", ".jpeg", ".png", ".webp"];

export default function Upload({ params }) {
  const notify = useNotice();
  const products = useLoad(() => api.products(), []);
  const datasets = useLoad(() => api.datasets(), []);
  const info = useLoad(() => api.info(), []);
  const [productId, setProductId] = useState("");
  const [datasetId, setDatasetId] = useState(params.dataset ?? "");
  const [sampleId, setSampleId] = useState("");
  const [files, setFiles] = useState([]);
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const input = useRef();

  const maxMb = info.data?.upload.max_file_mb;
  const maxFiles = info.data?.upload.max_files_per_batch ?? 50;

  // Pre-select the product when arriving from a dataset link.
  useEffect(() => {
    if (datasetId && datasets.data && !productId) {
      const d = datasets.data.find((x) => String(x.id) === String(datasetId));
      if (d) setProductId(String(d.product_id));
    }
  }, [datasetId, datasets.data, productId]);

  const visibleDatasets = (datasets.data ?? []).filter((d) => !productId || String(d.product_id) === productId);

  const queue = useMemo(
    () =>
      files.map((file) => {
        const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
        let problem = null;
        if (!ALLOWED.includes(ext)) problem = "Unsupported type";
        else if (maxMb && file.size > maxMb * 1024 * 1024) problem = `Over ${maxMb} MB`;
        return { file, problem, url: problem ? null : URL.createObjectURL(file) };
      }),
    [files, maxMb]
  );
  useEffect(() => () => queue.forEach((q) => q.url && URL.revokeObjectURL(q.url)), [queue]);

  const addFiles = (list) => {
    const combined = [...files, ...Array.from(list)];
    setResult(null);
    if (combined.length > maxFiles) notify(`Only ${maxFiles} files can be uploaded at a time.`, "warn");
    setFiles(combined.slice(0, maxFiles));
  };

  const sendable = queue.filter((q) => !q.problem).map((q) => q.file);

  const submit = async () => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const outcome = await api.uploadImages(datasetId, sendable, sampleId.trim());
      setResult(outcome);
      const rejectedNames = new Set(outcome.rejected.map((r) => r.filename));
      const sent = new Set(sendable);
      // Keep files that failed (or were never sent) so they can be reviewed; drop the saved ones.
      setFiles((prev) => prev.filter((f) => !sent.has(f) || rejectedNames.has(f.name)));
      if (outcome.accepted_count) notify(`${outcome.accepted_count} image(s) uploaded`);
      datasets.reload();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="stack">
      <PageHead title="Upload images">
        Add JPG, PNG or WEBP images to a dataset. Originals are stored untouched; every file is checked before it is accepted.
      </PageHead>

      <section className="panel">
        <div className="form-row">
          <label className="field">Product
            <select value={productId} onChange={(e) => { setProductId(e.target.value); setDatasetId(""); }}>
              <option value="">Select a product</option>
              {products.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </select>
          </label>
          <label className="field">Dataset
            <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
              <option value="">Select a dataset</option>
              {visibleDatasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>
          </label>
          <label className="field">Sample ID (optional)
            <input value={sampleId} maxLength={100} placeholder="e.g. serial number of the part" onChange={(e) => setSampleId(e.target.value)} />
          </label>
        </div>
        <p className="muted" style={{ marginTop: 10 }}>
          Photos of the same physical part should share a sample ID. They are then always kept in the same train, validation or test set.
        </p>
        {datasets.data?.length === 0 && (
          <div className="note warn" style={{ marginTop: 12 }}>
            There are no datasets yet. <button className="btn small" onClick={() => navigate("datasets")}>Create a dataset</button>
          </div>
        )}
      </section>

      <section className="panel">
        <label
          className={`drop ${over ? "over" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); addFiles(e.dataTransfer.files); }}
        >
          <b>Drop images here or click to choose</b>
          <span className="muted">JPG, JPEG, PNG, WEBP{maxMb ? ` · up to ${maxMb} MB each` : ""} · up to {maxFiles} files</span>
          <input ref={input} type="file" multiple hidden accept=".jpg,.jpeg,.png,.webp" onChange={(e) => { addFiles(e.target.files); e.target.value = ""; }} />
        </label>

        {queue.length > 0 && (
          <>
            <div className="queue">
              {queue.map((q, i) => (
                <figure key={`${q.file.name}-${i}`} className={q.problem ? "bad" : ""}>
                  {q.url ? <img src={q.url} alt="" /> : <img alt="" />}
                  <button type="button" aria-label={`Remove ${q.file.name}`} onClick={() => setFiles(files.filter((_, j) => j !== i))}>×</button>
                  <figcaption title={q.file.name}>{q.problem ?? q.file.name}</figcaption>
                  <figcaption className="muted">{formatBytes(q.file.size)}</figcaption>
                </figure>
              ))}
            </div>
            <div className="actions" style={{ marginTop: 16 }}>
              <button className="btn primary" disabled={busy || !datasetId || sendable.length === 0} onClick={submit}>
                {busy ? "Uploading…" : `Upload ${sendable.length} image${sendable.length === 1 ? "" : "s"}`}
              </button>
              <button className="btn" disabled={busy} onClick={() => setFiles([])}>Clear list</button>
              {!datasetId && <span className="muted" style={{ alignSelf: "center" }}>Choose a dataset first.</span>}
            </div>
          </>
        )}
        {error && <div style={{ marginTop: 14 }}><ErrorNote error={error} /></div>}
      </section>

      {result && (
        <section className="panel">
          <h2 style={{ marginBottom: 10 }}>Upload result</h2>
          {result.accepted_count > 0 && (
            <div className="note success">
              {result.accepted_count} uploaded.{" "}
              {result.accepted.filter((a) => a.duplicate_of).length > 0 &&
                `${result.accepted.filter((a) => a.duplicate_of).length} identical to an image already in this dataset (kept; they will stay together when splitting).`}{" "}
              <button className="btn small" onClick={() => navigate("gallery", { dataset: datasetId })}>View in gallery</button>
            </div>
          )}
          {result.rejected.length > 0 && (
            <div className="note error" style={{ marginTop: 10 }}>
              <b>{result.rejected.length} rejected</b>
              <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
                {result.rejected.map((r, i) => <li key={i}>{r.message}</li>)}
              </ul>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
