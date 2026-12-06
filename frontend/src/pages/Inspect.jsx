import { useEffect, useRef, useState } from "react";
import { api, assetUrl } from "../api.js";
import { formatDate, navigate, useDebounced, useLoad, useNotice } from "../hooks.js";
import { formatPct, sortedProbRows, statusLabel, validateInspectionFile } from "../utils.js";
import { AlertIcon, CheckCircleIcon, CloseIcon, CpuIcon, ScanIcon, UploadIcon } from "../components/Icons.jsx";
import { BarList, Empty, ErrorNote, LoadingBlock, Modal, PageHead, StatCard } from "../components/ui.jsx";

const HISTORY_PAGE = 15;

export default function Inspect({ params }) {
  const notify = useNotice();
  const products = useLoad(() => api.products(), []);
  const info = useLoad(() => api.info(), []);
  const [productId, setProductId] = useState(params.product ?? "");
  const [activeModel, setActiveModel] = useState(null);
  const [modelChecked, setModelChecked] = useState(false);
  const [modelError, setModelError] = useState(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [latestResult, setLatestResult] = useState(null);

  const [historyFilterProduct, setHistoryFilterProduct] = useState("");
  const [historyFilterResult, setHistoryFilterResult] = useState("");
  const [historySearch, setHistorySearch] = useState("");
  const [historySort, setHistorySort] = useState("newest");
  const [historyPage, setHistoryPage] = useState(0);
  const debouncedSearch = useDebounced(historySearch);

  const [history, setHistory] = useState({ items: [], total: 0, summary: { total: 0, ok_count: 0, ng_count: 0 } });
  const [historyLoading, setHistoryLoading] = useState(false);
  const [detailRecord, setDetailRecord] = useState(null);

  const fileInput = useRef();
  const inFlightRef = useRef(false);
  const maxMb = info.data?.upload?.max_file_mb;

  useEffect(() => {
    if (!productId && products.data?.length) {
      setProductId(String(products.data[0].id));
    }
  }, [productId, products.data]);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  useEffect(() => {
    let cancelled = false;
    if (!productId) {
      setActiveModel(null);
      setModelChecked(false);
      setModelError(null);
      return;
    }
    setModelChecked(false);
    setModelError(null);
    api
      .activeModel(productId)
      .then((m) => {
        if (!cancelled) {
          setActiveModel(m);
          setModelChecked(true);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setActiveModel(null);
          setModelChecked(true);
          if (err?.status !== 404 && err?.code !== "no_active_model") {
            setModelError(err);
          }
        }
      });
    return () => {
      cancelled = true;
    };
  }, [productId]);

  useEffect(() => {
    setHistoryPage(0);
  }, [historyFilterProduct, historyFilterResult, debouncedSearch, historySort]);

  const loadHistory = async () => {
    setHistoryLoading(true);
    try {
      const data = await api.inspections({
        product_id: historyFilterProduct || undefined,
        result: historyFilterResult || undefined,
        search: debouncedSearch || undefined,
        sort: historySort,
        limit: HISTORY_PAGE,
        offset: historyPage * HISTORY_PAGE,
      });
      setHistory(data);
    } catch (err) {
      notify(err.message || "Failed to load inspection history", "error");
    } finally {
      setHistoryLoading(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, [historyFilterProduct, historyFilterResult, debouncedSearch, historySort, historyPage]);

  const handleFilePick = (files) => {
    const file = files?.[0];
    if (fileInput.current) fileInput.current.value = "";
    if (!file) return;

    const validationMessage = validateInspectionFile(file, maxMb);
    if (validationMessage) {
      setSelectedFile(null);
      setLatestResult(null);
      setError(new Error(validationMessage));
      return;
    }

    setSelectedFile(file);
    setLatestResult(null);
    setError(null);
  };

  const runInspection = async () => {
    if (!productId || !selectedFile || !activeModel || !activeModel.file_exists || inFlightRef.current || busy) {
      return;
    }
    inFlightRef.current = true;
    setBusy(true);
    setError(null);
    try {
      const res = await api.runInspection(productId, selectedFile);
      setLatestResult(res);
      notify(
        `Inspection complete: ${statusLabel(res.result)} (${formatPct(res.confidence)})`,
        res.result === "OK" ? "success" : "warn"
      );
      setHistoryPage(0);
      await loadHistory();
    } catch (err) {
      setError(err);
    } finally {
      inFlightRef.current = false;
      setBusy(false);
    }
  };

  const probRows = sortedProbRows(latestResult?.probabilities);
  const detailProbRows = sortedProbRows(detailRecord?.probabilities);
  const historyPages = Math.max(1, Math.ceil((history.total || 0) / HISTORY_PAGE));

  return (
    <div className="stack">
      <PageHead
        title="Quality inspection"
        actions={
          <button className="btn" onClick={() => navigate("models", productId ? { product: productId } : {})}>
            <CpuIcon size={15} /> Manage models
          </button>
        }
      >
        Upload a product image to classify it as GOOD or DEFECTIVE using the product&apos;s active registered YOLO model and persist the inspection record.
      </PageHead>

      <div className="grid-2">
        <section className="panel stack">
          <div className="panel-head">
            <h2>1. Select product &amp; image</h2>
          </div>

          <label className="field">
            Product
            <select
              disabled={busy}
              value={productId}
              onChange={(e) => { setProductId(e.target.value); setLatestResult(null); setError(null); }}
            >
              <option value="">Select a product</option>
              {products.data?.map((p) => (
                <option key={p.id} value={p.id}>{p.name}</option>
              ))}
            </select>
          </label>

          {modelError && <ErrorNote error={modelError} />}

          {productId && modelChecked && !modelError && (
            activeModel ? (
              activeModel.file_exists ? (
                <div className="note success" style={{ display: "grid", gap: 4 }}>
                  <div>
                    Active model: <b>{activeModel.name}</b> (v{activeModel.version})
                    {activeModel.architecture && <> · <code>{activeModel.architecture}</code></>}
                  </div>
                  <div style={{ fontSize: "0.82rem" }}>
                    {activeModel.val_accuracy != null && (
                      <>Val Acc: <b className="num">{(activeModel.val_accuracy * 100).toFixed(1)}%</b></>
                    )}
                    {activeModel.test_accuracy != null && (
                      <> · Test Acc: <b className="num">{(activeModel.test_accuracy * 100).toFixed(2)}%</b></>
                    )}
                  </div>
                </div>
              ) : (
                <div className="note error">
                  Active model <b>{activeModel.name}</b> (v{activeModel.version}) weights file is missing on disk.{" "}
                  <button className="btn small" onClick={() => navigate("models", { product: productId })}>
                    Select another model
                  </button>
                </div>
              )
            ) : (
              <div className="note warn">
                No active model is configured for this product.{" "}
                <button className="btn small" onClick={() => navigate("models", { product: productId })}>
                  Activate a model
                </button>
              </div>
            )
          )}

          <label
            className={`drop ${over ? "over" : ""}`}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); if (!busy) handleFilePick(e.dataTransfer.files); }}
          >
            <input
              ref={fileInput}
              type="file"
              accept=".jpg,.jpeg,.png,.webp"
              hidden
              disabled={busy}
              onChange={(e) => handleFilePick(e.target.files)}
            />
            <UploadIcon size={24} />
            <b>{selectedFile ? selectedFile.name : "Drop an inspection image here or click to browse"}</b>
            <span className="muted" style={{ fontSize: "0.84rem" }}>
              Supported formats: JPG, JPEG, PNG, WEBP{maxMb ? ` · up to ${maxMb} MB` : ""}
            </span>
          </label>

          {previewUrl && (
            <div style={{ textAlign: "center" }}>
              <img
                src={previewUrl}
                alt="Selected inspection preview"
                style={{ maxHeight: 240, maxWidth: "100%", borderRadius: "var(--radius-sm)", border: "1px solid var(--line)" }}
              />
            </div>
          )}

          {error && <ErrorNote error={error} />}

          <div className="actions">
            <button
              className="btn primary"
              disabled={!productId || !selectedFile || !activeModel || !activeModel.file_exists || busy}
              onClick={runInspection}
            >
              <ScanIcon size={15} /> {busy ? "Inspecting…" : "Run inspection"}
            </button>
            {selectedFile && (
              <button
                className="btn"
                disabled={busy}
                onClick={() => {
                  setSelectedFile(null);
                  setLatestResult(null);
                  setError(null);
                  if (fileInput.current) fileInput.current.value = "";
                }}
              >
                Clear
              </button>
            )}
          </div>
        </section>

        <section className="panel stack">
          <div className="panel-head">
            <h2>2. Inspection result</h2>
          </div>

          {!latestResult ? (
            <Empty title="No inspection run yet">
              <p>Select a product with an active model, choose an image, and click &ldquo;Run inspection&rdquo;.</p>
            </Empty>
          ) : (
            <div className="report-card">
              <div className="report-head">
                <div className="actions">
                  <span className={`chip ${latestResult.result === "OK" ? "ok" : "ng"}`} style={{ fontSize: "0.95rem", padding: "6px 14px" }}>
                    {latestResult.result === "OK" ? <CheckCircleIcon size={16} /> : <AlertIcon size={16} />}
                    {statusLabel(latestResult.result)}
                  </span>
                  <span className="muted">
                    Predicted class: <b>{latestResult.predicted_class || "–"}</b>
                  </span>
                </div>
                <span className="num" style={{ fontSize: "1.25rem", fontWeight: 700 }}>
                  {formatPct(latestResult.confidence)}
                </span>
              </div>

              {(latestResult.image_url || previewUrl) && (
                <div style={{ textAlign: "center" }}>
                  <img
                    src={latestResult.image_url ? assetUrl(latestResult.image_url) : previewUrl}
                    alt={`Inspected ${latestResult.product_name}`}
                    style={{ maxHeight: 240, maxWidth: "100%", borderRadius: "var(--radius-sm)", border: "1px solid var(--line)" }}
                  />
                </div>
              )}

              <div className="report-metrics">
                <div className="report-metric">
                  <span>Product</span>
                  <b>{latestResult.product_name}</b>
                </div>
                <div className="report-metric">
                  <span>Predicted class</span>
                  <b>{latestResult.predicted_class || "–"}</b>
                </div>
                <div className="report-metric">
                  <span>Model</span>
                  <b>{latestResult.model_name ? `${latestResult.model_name} v${latestResult.model_version}` : "–"}</b>
                </div>
                <div className="report-metric">
                  <span>Defect category</span>
                  <b>{latestResult.defect_category_name || (latestResult.result === "OK" ? "None (GOOD)" : latestResult.predicted_class || "Unmapped")}</b>
                </div>
                <div className="report-metric">
                  <span>Inspected at</span>
                  <b>{formatDate(latestResult.inspected_at)}</b>
                </div>
                <div className="report-metric">
                  <span>Record ID</span>
                  <b className="num">#{latestResult.id}</b>
                </div>
              </div>

              {probRows.length > 0 && (
                <div>
                  <div className="muted" style={{ fontSize: "0.82rem", marginBottom: 8 }}>
                    Class probabilities (%)
                  </div>
                  <BarList rows={probRows} suffix="%" />
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      <div className="figures">
        <StatCard label="Total inspections" value={history.summary?.total ?? 0} icon={ScanIcon} sub="Matching product filter" />
        <StatCard label="GOOD (OK)" value={history.summary?.ok_count ?? 0} icon={CheckCircleIcon} tone="ok" sub="Passed units" />
        <StatCard label="DEFECTIVE (NG)" value={history.summary?.ng_count ?? 0} icon={AlertIcon} tone="ng" sub="Flagged defects" />
      </div>

      <section className="panel">
        <div className="panel-head">
          <div>
            <h2>Inspection history</h2>
            <span className="muted" style={{ fontSize: "0.85rem" }}>Saved results from past inspections</span>
          </div>
          <div className="filters" style={{ marginBottom: 0 }}>
            <select aria-label="Filter by product" value={historyFilterProduct} onChange={(e) => setHistoryFilterProduct(e.target.value)}>
              <option value="">All products</option>
              {products.data?.map((p) => (
                <option key={p.id} value={p.id}>{p.name}</option>
              ))}
            </select>
            <select aria-label="Filter by status" value={historyFilterResult} onChange={(e) => setHistoryFilterResult(e.target.value)}>
              <option value="">All results</option>
              <option value="OK">GOOD (OK)</option>
              <option value="NG">DEFECTIVE (NG)</option>
            </select>
            <input
              aria-label="Search inspections"
              type="search"
              placeholder="Search class, model, product…"
              value={historySearch}
              onChange={(e) => setHistorySearch(e.target.value)}
            />
            <select aria-label="Sort inspections" value={historySort} onChange={(e) => setHistorySort(e.target.value)}>
              <option value="newest">Newest first</option>
              <option value="oldest">Oldest first</option>
              <option value="confidence_desc">Highest confidence</option>
              <option value="confidence_asc">Lowest confidence</option>
            </select>
          </div>
        </div>

        {historyLoading && history.items.length === 0 ? (
          <LoadingBlock text="Loading inspection history…" />
        ) : history.items.length === 0 ? (
          <Empty title="No inspection records match">
            <p>Completed inspections will appear here with confidence scores and saved images.</p>
          </Empty>
        ) : (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Image</th>
                    <th>Product</th>
                    <th>Status</th>
                    <th>Predicted class</th>
                    <th className="right">Confidence</th>
                    <th>Model</th>
                    <th>Inspected at</th>
                    <th className="right">Details</th>
                  </tr>
                </thead>
                <tbody>
                  {history.items.map((item) => (
                    <tr key={item.id}>
                      <td className="num muted">#{item.id}</td>
                      <td>
                        <img
                          src={assetUrl(item.image_url)}
                          alt={`Inspection ${item.id}`}
                          style={{ width: 52, height: 40, objectFit: "cover", borderRadius: 6, border: "1px solid var(--line)" }}
                        />
                      </td>
                      <td><b>{item.product_name}</b></td>
                      <td>
                        <span className={`chip ${item.result === "OK" ? "ok" : "ng"}`}>
                          {statusLabel(item.result)}
                        </span>
                      </td>
                      <td>{item.predicted_class || "–"}</td>
                      <td className="right num">{formatPct(item.confidence)}</td>
                      <td className="muted" style={{ fontSize: "0.86rem" }}>
                        {item.model_name ? `${item.model_name} v${item.model_version}` : "–"}
                      </td>
                      <td className="muted" style={{ fontSize: "0.84rem" }}>{formatDate(item.inspected_at)}</td>
                      <td className="right">
                        <button className="btn small" onClick={() => setDetailRecord(item)}>View</button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="pager">
              <span className="muted num">{history.total} record{history.total === 1 ? "" : "s"}</span>
              <div className="actions">
                <button className="btn small" disabled={historyPage === 0} onClick={() => setHistoryPage(historyPage - 1)}>Previous</button>
                <span className="num" style={{ alignSelf: "center", fontSize: "0.86rem" }}>Page {historyPage + 1} of {historyPages}</span>
                <button className="btn small" disabled={historyPage + 1 >= historyPages} onClick={() => setHistoryPage(historyPage + 1)}>Next</button>
              </div>
            </div>
          </>
        )}
      </section>

      {detailRecord && (
        <Modal onClose={() => setDetailRecord(null)} label={`Inspection record #${detailRecord.id}`}>
          <div className="annotation-modal-head">
            <div>
              <h2>Inspection #{detailRecord.id}</h2>
              <p className="muted">{detailRecord.product_name}</p>
            </div>
            <button type="button" className="icon-btn" onClick={() => setDetailRecord(null)} aria-label="Close">
              <CloseIcon size={16} />
            </button>
          </div>
          <div className="modal-grid">
            <div style={{ textAlign: "center" }}>
              <img
                src={assetUrl(detailRecord.image_url)}
                alt={`Inspection ${detailRecord.id}`}
                style={{ maxWidth: "100%", maxHeight: 420, borderRadius: "var(--radius-sm)", border: "1px solid var(--line)" }}
              />
            </div>
            <div className="stack">
              <dl>
                <dt>Status</dt>
                <dd>
                  <span className={`chip ${detailRecord.result === "OK" ? "ok" : "ng"}`}>
                    {statusLabel(detailRecord.result)}
                  </span>
                </dd>
                <dt>Predicted class</dt>
                <dd>{detailRecord.predicted_class || "–"}</dd>
                <dt>Confidence</dt>
                <dd className="num">{formatPct(detailRecord.confidence)}</dd>
                <dt>Defect category</dt>
                <dd>{detailRecord.defect_category_name || (detailRecord.result === "OK" ? "None (GOOD)" : detailRecord.predicted_class || "–")}</dd>
                <dt>Model</dt>
                <dd>{detailRecord.model_name ? `${detailRecord.model_name} v${detailRecord.model_version}` : "–"}</dd>
                <dt>Inspected at</dt>
                <dd>{formatDate(detailRecord.inspected_at)}</dd>
                <dt>Record ref</dt>
                <dd><code>{detailRecord.image_path}</code></dd>
              </dl>
              {detailProbRows.length > 0 && (
                <div>
                  <div className="muted" style={{ fontSize: "0.82rem", marginBottom: 8 }}>
                    Class probabilities (%)
                  </div>
                  <BarList rows={detailProbRows} suffix="%" />
                </div>
              )}
            </div>
          </div>
        </Modal>
      )}
    </div>
  );
}
