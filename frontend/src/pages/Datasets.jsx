import { Fragment, useState } from "react";
import { api, assetUrl } from "../api.js";
import { formatBytes, formatDate, navigate, useLoad, useNotice } from "../hooks.js";
import {
  AlertIcon,
  CheckCircleIcon,
  CloseIcon,
  DatabaseIcon,
  DownloadIcon,
  ImageIcon,
  PlusIcon,
  SplitIcon,
  TrashIcon,
  UploadIcon,
} from "../components/Icons.jsx";
import { ConfirmModal, Empty, ErrorNote, LoadingBlock, Modal, PageHead, SplitStrip } from "../components/ui.jsx";

function Report({ report, dataset, onExport, exporting }) {
  if (report.kind === "consistency") {
    const r = report.data;
    return r.consistent ? (
      <div className="note success">
        <CheckCircleIcon size={15} /> All {r.records_checked.toLocaleString()} records match the files on disk.
      </div>
    ) : (
      <div className="note warn">
        {r.missing_files.length > 0 && (
          <p>{r.missing_files.length} record(s) have no file on disk (image ids: {r.missing_files.map((m) => m.image_id).join(", ")}).</p>
        )}
        {r.orphan_files.length > 0 && (
          <p>{r.orphan_files.length} file(s) on disk have no database record: {r.orphan_files.join(", ")}.</p>
        )}
      </div>
    );
  }

  if (report.kind === "split") {
    const s = report.data;
    const isFs = dataset?.source_type === "filesystem";
    return (
      <div className="report-card">
        <div className="report-head">
          <b>
            {isFs ? "Filesystem split distribution" : "Split preview"}{" "}
            <span className="muted" style={{ fontWeight: 400 }}>(nothing is moved or copied)</span>
          </b>
          <span className="chip">{s.total_groups.toLocaleString()} independent group(s)</span>
        </div>
        <SplitStrip
          splits={{
            train: s.splits.train.images,
            val: s.splits.val.images,
            test: s.splits.test.images,
          }}
        />
        <div className="report-metrics">
          <div className="report-metric"><span>Total images</span><b className="num">{s.total_images.toLocaleString()}</b></div>
          <div className="report-metric"><span>Train</span><b className="num">{s.splits.train.images.toLocaleString()}</b></div>
          <div className="report-metric"><span>Validation</span><b className="num">{s.splits.val.images.toLocaleString()}</b></div>
          <div className="report-metric"><span>Test</span><b className="num">{s.splits.test.images.toLocaleString()}</b></div>
          <div className="report-metric"><span>Cross-split leakage</span><b className="num">{s.groups_spanning_multiple_splits}</b></div>
        </div>
        {s.warnings.length > 0 && (
          <div className="note warn">
            <ul className="issue-list">
              {s.warnings.map((w) => <li key={w}>{w}</li>)}
            </ul>
          </div>
        )}
      </div>
    );
  }

  if (report.kind === "validation") {
    const v = report.data;
    const isFs = v.source_type === "filesystem";
    const splitClassRows = v.split_class_counts ? Object.keys(v.class_counts || {}) : [];
    return (
      <div className="report-card">
        <div className="report-head">
          <div className="actions">
            <b>{isFs ? "Filesystem dataset structure & validation report" : "Dataset validation"}</b>
            <span className={`chip ${v.ready_for_export ? "ok" : "ng"}`}>
              {v.ready_for_export ? <CheckCircleIcon size={13} /> : <AlertIcon size={13} />}
              {v.status}
            </span>
            {isFs && v.source_path && <code>{v.source_path}</code>}
          </div>
          {!isFs && v.ready_for_export && (
            <button className="btn small primary" disabled={exporting} onClick={() => onExport(report.id)}>
              <DownloadIcon size={14} /> {exporting ? "Exporting YOLO…" : "Export YOLO ZIP"}
            </button>
          )}
        </div>

        <SplitStrip splits={v.splits} />

        <div className="report-metrics">
          <div className="report-metric"><span>Total images</span><b className="num">{v.summary.total_images.toLocaleString()}</b></div>
          <div className="report-metric"><span>OK / Good</span><b className="num">{v.summary.ok_images.toLocaleString()}</b></div>
          <div className="report-metric"><span>NG / Defective</span><b className="num">{v.summary.ng_images.toLocaleString()}</b></div>
          <div className="report-metric"><span>Unlabelled</span><b className="num">{v.summary.unlabelled_images.toLocaleString()}</b></div>
          <div className="report-metric"><span>Needs review</span><b className="num">{v.summary.needs_review_images.toLocaleString()}</b></div>
          <div className="report-metric"><span>Train / Val / Test</span><b className="num">{v.splits.train} / {v.splits.val} / {v.splits.test}</b></div>
          {v.dimensions?.min_width != null && (
            <div className="report-metric">
              <span>Resolution range</span>
              <b className="num">{v.dimensions.min_width}–{v.dimensions.max_width} px</b>
            </div>
          )}
        </div>

        {splitClassRows.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Class</th>
                  <th className="right">Train</th>
                  <th className="right">Validation</th>
                  <th className="right">Test</th>
                  <th className="right">Total</th>
                </tr>
              </thead>
              <tbody>
                {splitClassRows.map((cls) => (
                  <tr key={cls}>
                    <td><b>{cls}</b></td>
                    <td className="right num">{(v.split_class_counts.train?.[cls] ?? 0).toLocaleString()}</td>
                    <td className="right num">{(v.split_class_counts.val?.[cls] ?? 0).toLocaleString()}</td>
                    <td className="right num">{(v.split_class_counts.test?.[cls] ?? 0).toLocaleString()}</td>
                    <td className="right num"><b>{(v.class_counts?.[cls] ?? 0).toLocaleString()}</b></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {v.errors.length > 0 && (
          <div className="note error">
            <b>{v.errors.length} validation error(s)</b>
            <ul className="issue-list">
              {v.errors.map((e, i) => <li key={`${e.code}-${i}`}>{e.message}</li>)}
            </ul>
          </div>
        )}
        {v.warnings.length > 0 && (
          <div className="note warn">
            <b>{v.warnings.length} warning(s)</b>
            <ul className="issue-list">
              {v.warnings.map((w, i) => <li key={`${w.code}-${i}`}>{w.message}</li>)}
            </ul>
          </div>
        )}
        {v.recommendations?.length > 0 && (
          <div className="note">
            <b>Recommendations</b>
            <ul className="issue-list">
              {v.recommendations.map((rec, i) => <li key={i}>{rec}</li>)}
            </ul>
          </div>
        )}
      </div>
    );
  }

  if (report.kind === "export") {
    const ex = report.data;
    return (
      <div className="report-card">
        <div className="report-head">
          <div className="actions">
            <b>YOLO dataset exported</b>
            <span className="chip ok"><CheckCircleIcon size={13} /> Ready to download</span>
          </div>
          <a className="btn small success" href={assetUrl(ex.download_url)} download={ex.zip_filename}>
            <DownloadIcon size={14} /> Download {ex.zip_filename} ({formatBytes(ex.zip_size_bytes)})
          </a>
        </div>
        <div className="report-metrics">
          <div className="report-metric"><span>Exported images</span><b className="num">{ex.total_images}</b></div>
          <div className="report-metric"><span>Train</span><b className="num">{ex.splits.train}</b></div>
          <div className="report-metric"><span>Validation</span><b className="num">{ex.splits.val}</b></div>
          <div className="report-metric"><span>Test</span><b className="num">{ex.splits.test}</b></div>
          <div className="report-metric"><span>Defect classes</span><b className="num">{ex.num_classes}</b></div>
        </div>
      </div>
    );
  }

  return null;
}

export default function Datasets() {
  const notify = useNotice();
  const [productFilter, setProductFilter] = useState("");
  const [sourceFilter, setSourceFilter] = useState("");
  const products = useLoad(() => api.products(), []);
  const { data: datasets, error, loading, reload } = useLoad(() => api.datasets(productFilter), [productFilter]);

  const [createMode, setCreateMode] = useState("uploaded");
  const [form, setForm] = useState({ product_id: "", name: "", description: "", source_path: "" });
  const [formError, setFormError] = useState(null);
  const [formBusy, setFormBusy] = useState(false);

  const [editing, setEditing] = useState(null);
  const [editBusy, setEditBusy] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(null);
  const [deleteBusy, setDeleteBusy] = useState(false);

  const [report, setReport] = useState(null);
  const [busyId, setBusyId] = useState(null);
  const [syncBusy, setSyncBusy] = useState(false);

  const create = async (e) => {
    e.preventDefault();
    setFormError(null);
    setFormBusy(true);
    try {
      if (createMode === "filesystem") {
        await api.registerFilesystemDataset({
          product_id: Number(form.product_id),
          source_path: form.source_path,
          name: form.name.trim() || null,
          description: form.description,
        });
        notify("Filesystem dataset registered");
      } else {
        await api.createDataset({
          product_id: Number(form.product_id),
          name: form.name,
          description: form.description,
        });
        notify("Uploaded dataset created");
      }
      setForm({ ...form, name: "", description: "", source_path: "" });
      reload();
      products.reload();
    } catch (err) {
      setFormError(err);
    } finally {
      setFormBusy(false);
    }
  };

  const handleSyncFilesystem = async () => {
    setSyncBusy(true);
    try {
      await api.syncFilesystemDatasets();
      notify("Filesystem datasets synced with disk");
      reload();
      products.reload();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setSyncBusy(false);
    }
  };

  const saveEdit = async (e) => {
    e.preventDefault();
    setEditBusy(true);
    try {
      await api.updateDataset(editing.id, { name: editing.name, description: editing.description });
      setEditing(null);
      notify("Dataset updated");
      reload();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setEditBusy(false);
    }
  };

  const handleDelete = async () => {
    if (!confirmDelete) return;
    setDeleteBusy(true);
    try {
      await api.deleteDataset(confirmDelete.id, confirmDelete.image_count > 0);
      notify(
        confirmDelete.source_type === "filesystem"
          ? "Filesystem dataset link removed (original files preserved on disk)"
          : "Dataset deleted"
      );
      setConfirmDelete(null);
      if (report?.id === confirmDelete.id) setReport(null);
      reload();
      products.reload();
    } catch (err) {
      notify(err.message, "error");
      setConfirmDelete(null);
    } finally {
      setDeleteBusy(false);
    }
  };

  const run = async (d, kind) => {
    setBusyId(d.id);
    try {
      let data;
      if (kind === "consistency") data = await api.consistency(d.id);
      else if (kind === "split") data = await api.splitPreview(d.id);
      else if (kind === "validation") data = await api.validateDataset(d.id);
      else if (kind === "export") {
        data = await api.exportDataset(d.id);
        notify("YOLO dataset ZIP generated");
      }
      setReport({ id: d.id, kind, data });
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusyId(null);
    }
  };

  const filteredDatasets = (datasets ?? []).filter((d) => !sourceFilter || d.source_type === sourceFilter);

  return (
    <div className="stack">
      <PageHead
        title="Datasets"
        actions={
          <button className="btn" disabled={syncBusy} onClick={handleSyncFilesystem}>
            <DatabaseIcon size={15} /> {syncBusy ? "Scanning…" : "Scan filesystem datasets"}
          </button>
        }
      >
        Manage uploaded image batches and pre-split filesystem datasets (such as <code>dataset/tyre</code>) without duplicating or altering original images.
      </PageHead>

      <form className="panel" onSubmit={create}>
        <div className="panel-head">
          <h2>New dataset</h2>
          <div className="segmented" role="tablist" aria-label="Dataset source type">
            <button
              type="button"
              className={`btn small ${createMode === "uploaded" ? "primary" : ""}`}
              onClick={() => { setCreateMode("uploaded"); setFormError(null); }}
            >
              Uploaded batch
            </button>
            <button
              type="button"
              className={`btn small ${createMode === "filesystem" ? "primary" : ""}`}
              onClick={() => { setCreateMode("filesystem"); setFormError(null); }}
            >
              Register filesystem folder
            </button>
          </div>
        </div>
        <div className="form-row">
          <label className="field">Product
            <select value={form.product_id} required onChange={(e) => setForm({ ...form, product_id: e.target.value })}>
              <option value="" disabled>Select a product</option>
              {products.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </select>
          </label>
          {createMode === "filesystem" && (
            <label className="field">Folder path (train/val/test)
              <input
                value={form.source_path}
                maxLength={500}
                required
                placeholder="e.g. dataset/tyre"
                onChange={(e) => setForm({ ...form, source_path: e.target.value })}
              />
            </label>
          )}
          <label className="field">Name {createMode === "filesystem" ? "(optional)" : ""}
            <input
              value={form.name}
              maxLength={100}
              required={createMode === "uploaded"}
              placeholder={createMode === "filesystem" ? "Auto-generated if empty" : "e.g. Batch 1 - morning shift"}
              onChange={(e) => setForm({ ...form, name: e.target.value })}
            />
          </label>
          <label className="field">Description (optional)
            <input
              value={form.description}
              maxLength={1000}
              placeholder="Shift, camera, or dataset split notes"
              onChange={(e) => setForm({ ...form, description: e.target.value })}
            />
          </label>
          <div>
            <button className="btn primary" type="submit" disabled={formBusy}>
              <PlusIcon size={15} /> {formBusy ? "Saving…" : createMode === "filesystem" ? "Register folder" : "Create dataset"}
            </button>
          </div>
        </div>
        {formError && <div style={{ marginTop: 12 }}><ErrorNote error={formError} /></div>}
      </form>

      <section className="panel">
        <div className="panel-head">
          <h2>All datasets ({filteredDatasets.length})</h2>
          <div className="filters" style={{ marginBottom: 0 }}>
            <select aria-label="Filter by product" value={productFilter} onChange={(e) => setProductFilter(e.target.value)}>
              <option value="">All products</option>
              {products.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </select>
            <select aria-label="Filter by source" value={sourceFilter} onChange={(e) => setSourceFilter(e.target.value)}>
              <option value="">All sources</option>
              <option value="filesystem">Filesystem</option>
              <option value="uploaded">Uploaded</option>
            </select>
          </div>
        </div>
        <ErrorNote error={error} onRetry={reload} />
        {loading && !datasets && <LoadingBlock text="Loading datasets…" />}
        {datasets && filteredDatasets.length === 0 && (
          <Empty title="No matching datasets">Create an uploaded dataset above or scan filesystem datasets.</Empty>
        )}
        {filteredDatasets.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Source</th>
                  <th>Product</th>
                  <th className="right">Images</th>
                  <th>Splits (T / V / T)</th>
                  <th>Classes</th>
                  <th className="right">Size</th>
                  <th>Created</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {filteredDatasets.map((d) => {
                  const isFs = d.source_type === "filesystem";
                  const classEntries = d.class_counts ? Object.entries(d.class_counts) : [];
                  return (
                    <Fragment key={d.id}>
                      <tr>
                        <td>
                          <b>{d.name}</b>
                          {d.source_path && (
                            <div className="muted" style={{ fontSize: "0.78rem" }}><code>{d.source_path}</code></div>
                          )}
                          {d.description && (
                            <div className="muted" style={{ fontSize: "0.82rem" }}>{d.description}</div>
                          )}
                        </td>
                        <td>
                          <span className={`chip ${isFs ? "ok" : ""}`}>
                            {isFs ? "Filesystem · Read-only" : "Uploaded"}
                          </span>
                        </td>
                        <td>{d.product_name}</td>
                        <td className="right num"><b>{d.image_count.toLocaleString()}</b></td>
                        <td className="num" style={{ fontSize: "0.84rem" }}>
                          {d.splits ? (
                            <span>
                              {d.splits.train.toLocaleString()} / {d.splits.val.toLocaleString()} / {d.splits.test.toLocaleString()}
                            </span>
                          ) : (
                            <span className="muted">Dynamic</span>
                          )}
                        </td>
                        <td>
                          {classEntries.length > 0 ? (
                            <div className="chips">
                              {classEntries.map(([cls, cnt]) => (
                                <span
                                  key={cls}
                                  className={`chip ${cls.toLowerCase() === "good" || cls.toLowerCase() === "ok" ? "ok" : "ng"}`}
                                >
                                  {cls}: <b className="num">{cnt.toLocaleString()}</b>
                                </span>
                              ))}
                            </div>
                          ) : (
                            <span className="muted" style={{ fontSize: "0.82rem" }}>Per-image</span>
                          )}
                        </td>
                        <td className="right num muted">{formatBytes(d.total_size_bytes)}</td>
                        <td className="muted" style={{ fontSize: "0.84rem" }}>{formatDate(d.created_at)}</td>
                        <td>
                          <div className="actions" style={{ justifyContent: "flex-end" }}>
                            {!isFs && (
                              <button className="btn small primary" onClick={() => navigate("upload", { dataset: d.id })}>
                                <UploadIcon size={13} /> Upload
                              </button>
                            )}
                            <button className="btn small" onClick={() => navigate("gallery", { dataset: d.id })}>
                              <ImageIcon size={13} /> View images
                            </button>
                            <button className="btn small" disabled={busyId === d.id} onClick={() => run(d, "consistency")}>
                              Check files
                            </button>
                            <button className="btn small" disabled={busyId === d.id} onClick={() => run(d, "split")}>
                              <SplitIcon size={13} /> {isFs ? "Splits" : "Preview split"}
                            </button>
                            <button className="btn small" disabled={busyId === d.id} onClick={() => run(d, "validation")}>
                              <CheckCircleIcon size={13} /> Validate
                            </button>
                            {!isFs && (
                              <button className="btn small" disabled={busyId === d.id} onClick={() => run(d, "export")}>
                                <DownloadIcon size={13} /> Export YOLO
                              </button>
                            )}
                            <button className="btn small" onClick={() => setEditing({ id: d.id, name: d.name, description: d.description || "" })}>
                              Edit
                            </button>
                            <button className="btn small danger" onClick={() => setConfirmDelete(d)} aria-label={`Delete ${d.name}`}>
                              <TrashIcon size={13} /> {isFs ? "Unlink" : "Delete"}
                            </button>
                          </div>
                        </td>
                      </tr>
                      {report?.id === d.id && (
                        <tr>
                          <td colSpan={9}>
                            <Report
                              report={report}
                              dataset={d}
                              exporting={busyId === d.id}
                              onExport={(id) => run({ id }, "export")}
                            />
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {editing && (
        <Modal label="Edit dataset" onClose={() => setEditing(null)} size="sm">
          <form onSubmit={saveEdit} className="stack">
            <div className="annotation-modal-head" style={{ marginBottom: 4 }}>
              <h2>Edit dataset</h2>
              <button type="button" className="icon-btn" onClick={() => setEditing(null)} aria-label="Close">
                <CloseIcon size={16} />
              </button>
            </div>
            <label className="field">Name
              <input value={editing.name} maxLength={100} required onChange={(e) => setEditing({ ...editing, name: e.target.value })} />
            </label>
            <label className="field">Description
              <textarea rows={3} value={editing.description} maxLength={1000} onChange={(e) => setEditing({ ...editing, description: e.target.value })} />
            </label>
            <div className="actions" style={{ justifyContent: "flex-end" }}>
              <button type="button" className="btn" onClick={() => setEditing(null)}>Cancel</button>
              <button type="submit" className="btn primary" disabled={editBusy}>
                {editBusy ? "Saving…" : "Save changes"}
              </button>
            </div>
          </form>
        </Modal>
      )}

      <ConfirmModal
        open={Boolean(confirmDelete)}
        title={confirmDelete?.source_type === "filesystem" ? "Unlink filesystem dataset" : "Delete dataset"}
        message={
          confirmDelete?.source_type === "filesystem"
            ? `Unlink "${confirmDelete.name}" from the database? Original files in "${confirmDelete.source_path}" will NOT be deleted.`
            : confirmDelete?.image_count > 0
              ? `"${confirmDelete.name}" contains ${confirmDelete.image_count} uploaded image(s). Deleting it permanently removes those database records and image files.`
              : `Delete empty dataset "${confirmDelete?.name}"?`
        }
        confirmLabel={confirmDelete?.source_type === "filesystem" ? "Unlink dataset" : "Delete dataset"}
        busy={deleteBusy}
        onConfirm={handleDelete}
        onCancel={() => setConfirmDelete(null)}
      />
    </div>
  );
}
