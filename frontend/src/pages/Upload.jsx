import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api.js";
import { formatBytes, navigate, useLoad, useNotice } from "../hooks.js";
import { CloseIcon, ImageIcon, PlusIcon, UploadIcon } from "../components/Icons.jsx";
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
  const [quickDsName, setQuickDsName] = useState("");
  const [creatingDs, setCreatingDs] = useState(false);
  const input = useRef();

  const maxMb = info.data?.upload.max_file_mb;
  const maxFiles = info.data?.upload.max_files_per_batch ?? 50;

  useEffect(() => {
    if (datasetId && datasets.data && !productId) {
      const d = datasets.data.find((x) => String(x.id) === String(datasetId));
      if (d) {
        setProductId(String(d.product_id));
        if (d.source_type === "filesystem") {
          setDatasetId("");
        }
      }
    }
  }, [datasetId, datasets.data, productId]);

  useEffect(() => {
    if (!productId && products.data?.length === 1) {
      setProductId(String(products.data[0].id));
    }
  }, [productId, products.data]);

  const writableDatasets = (datasets.data ?? []).filter(
    (d) => d.source_type !== "filesystem" && (!productId || String(d.product_id) === productId)
  );
  const allWritableDatasets = (datasets.data ?? []).filter((d) => d.source_type !== "filesystem");

  const queue = useMemo(
    () =>
      files.map((file) => {
        const dotIdx = file.name.lastIndexOf(".");
        const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
        let problem = null;
        if (!ALLOWED.includes(ext)) problem = "Unsupported type";
        else if (file.size === 0) problem = "Empty file (0 B)";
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

  const createQuickDataset = async (e) => {
    e.preventDefault();
    if (!productId || !quickDsName.trim()) return;
    setCreatingDs(true);
    setError(null);
    try {
      const created = await api.createDataset({
        product_id: Number(productId),
        name: quickDsName.trim(),
        description: "Uploaded image batch",
      });
      setQuickDsName("");
      await datasets.reload();
      setDatasetId(String(created.id));
      notify(`Created dataset "${created.name}"`);
    } catch (err) {
      setError(err);
    } finally {
      setCreatingDs(false);
    }
  };

  const submit = async () => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const outcome = await api.uploadImages(datasetId, sendable, sampleId.trim());
      setResult(outcome);
      const rejectedNames = new Set(outcome.rejected.map((r) => r.filename));
      const sent = new Set(sendable);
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
        Add JPG, JPEG, PNG or WEBP images to an uploaded dataset. Originals are stored untouched; every file is checked for size, format, integrity, and duplicates.
      </PageHead>

      <section className="panel">
        <div className="panel-head">
          <h2>Destination &amp; sample metadata</h2>
        </div>
        <div className="form-row">
          <label className="field">Product
            <select value={productId} onChange={(e) => { setProductId(e.target.value); setDatasetId(""); }}>
              <option value="">Select a product</option>
              {products.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </select>
          </label>
          <label className="field">Uploaded dataset
            <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
              <option value="">Select an uploaded dataset</option>
              {writableDatasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.image_count} image{d.image_count === 1 ? "" : "s"})
                </option>
              ))}
            </select>
          </label>
          <label className="field">Sample ID (optional)
            <input value={sampleId} maxLength={100} placeholder="e.g. serial number of the part" onChange={(e) => setSampleId(e.target.value)} />
          </label>
        </div>
        <p className="muted" style={{ marginTop: 12, fontSize: "0.86rem" }}>
          Photos of the same physical part should share a sample ID. They are then always kept in the same train, validation or test set.
        </p>

        {productId && writableDatasets.length === 0 && (
          <form onSubmit={createQuickDataset} className="note warn" style={{ marginTop: 12, display: "grid", gap: 10 }}>
            <div>
              No writable uploaded dataset exists for this product yet (read-only filesystem datasets like <code>dataset/tyre</code> are preserved untouched). Create an uploaded batch below:
            </div>
            <div className="actions">
              <input
                value={quickDsName}
                required
                maxLength={100}
                placeholder="e.g. New Tyre Batch 1"
                onChange={(e) => setQuickDsName(e.target.value)}
                style={{ flex: 1, minWidth: 200, padding: "7px 10px", borderRadius: "var(--radius-sm)", border: "1px solid var(--line-strong)", background: "var(--panel)" }}
              />
              <button className="btn small primary" type="submit" disabled={creatingDs}>
                <PlusIcon size={14} /> {creatingDs ? "Creating…" : "Create dataset"}
              </button>
            </div>
          </form>
        )}

        {!productId && allWritableDatasets.length === 0 && datasets.data && (
          <div className="note warn" style={{ marginTop: 12 }}>
            Select a product above to create an uploaded dataset, or go to <button type="button" className="btn small" onClick={() => navigate("datasets")}>Datasets</button>.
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
          <span className="figure-icon" style={{ width: 42, height: 42, borderRadius: "50%" }}>
            <UploadIcon size={20} />
          </span>
          <b>Drop images here or click to choose</b>
          <span className="muted" style={{ fontSize: "0.86rem" }}>
            JPG, JPEG, PNG, WEBP{maxMb ? ` · up to ${maxMb} MB each` : ""} · up to {maxFiles} files
          </span>
          <input ref={input} type="file" multiple hidden accept=".jpg,.jpeg,.png,.webp" onChange={(e) => { addFiles(e.target.files); e.target.value = ""; }} />
        </label>

        {queue.length > 0 && (
          <>
            <div className="queue">
              {queue.map((q, i) => (
                <figure key={`${q.file.name}-${i}`} className={q.problem ? "bad" : ""}>
                  {q.url ? <img src={q.url} alt="" /> : <img alt="" />}
                  <button type="button" aria-label={`Remove ${q.file.name}`} onClick={() => setFiles(files.filter((_, j) => j !== i))}>
                    <CloseIcon size={12} />
                  </button>
                  <figcaption title={q.file.name}>{q.problem ?? q.file.name}</figcaption>
                  <figcaption className="muted">{formatBytes(q.file.size)}</figcaption>
                </figure>
              ))}
            </div>
            <div className="actions" style={{ marginTop: 18 }}>
              <button className="btn primary" disabled={busy || !datasetId || sendable.length === 0} onClick={submit}>
                <UploadIcon size={15} />
                {busy ? "Uploading…" : `Upload ${sendable.length} image${sendable.length === 1 ? "" : "s"}`}
              </button>
              <button className="btn" disabled={busy} onClick={() => setFiles([])}>Clear list</button>
              {!datasetId && <span className="muted" style={{ fontSize: "0.86rem" }}>Choose or create an uploaded dataset first.</span>}
            </div>
          </>
        )}
        {error && <div style={{ marginTop: 14 }}><ErrorNote error={error} /></div>}
      </section>

      {result && (
        <section className="panel">
          <div className="panel-head">
            <h2>Upload result</h2>
          </div>
          {result.accepted_count > 0 && (
            <div className="note success" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
              <span>
                {result.accepted_count} uploaded.{" "}
                {result.accepted.filter((a) => a.duplicate_of).length > 0 &&
                  `${result.accepted.filter((a) => a.duplicate_of).length} identical to an image already in this dataset (kept; they will stay together when splitting).`}
              </span>
              <button className="btn small" onClick={() => navigate("gallery", { dataset: datasetId })}>
                <ImageIcon size={14} /> View in gallery
              </button>
            </div>
          )}
          {result.rejected.length > 0 && (
            <div className="note error" style={{ marginTop: 10 }}>
              <b>{result.rejected.length} rejected</b>
              <ul className="issue-list">
                {result.rejected.map((r, i) => <li key={i}>{r.message}</li>)}
              </ul>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
