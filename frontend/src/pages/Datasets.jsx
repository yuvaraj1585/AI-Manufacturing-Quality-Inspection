import { Fragment, useState } from "react";
import { api } from "../api.js";
import { formatDate, navigate, useLoad, useNotice } from "../hooks.js";
import { Empty, ErrorNote, PageHead } from "../components/ui.jsx";

function Report({ report }) {
  if (report.kind === "consistency") {
    const r = report.data;
    return r.consistent ? (
      <div className="note success">All {r.records_checked} records match the files on disk.</div>
    ) : (
      <div className="note warn">
        {r.missing_files.length > 0 && <p>{r.missing_files.length} record(s) have no file on disk (image ids: {r.missing_files.map((m) => m.image_id).join(", ")}).</p>}
        {r.orphan_files.length > 0 && <p>{r.orphan_files.length} file(s) on disk have no database record: {r.orphan_files.join(", ")}.</p>}
      </div>
    );
  }
  const s = report.data;
  return (
    <div className="note">
      <p><b>Split preview</b> (nothing is moved or copied): {s.total_images} images in {s.total_groups} independent sample group(s).</p>
      <p className="num">Train {s.splits.train.images} · Validation {s.splits.val.images} · Test {s.splits.test.images} — groups split across sets: {s.groups_spanning_multiple_splits}</p>
      {s.warnings.map((w) => <p key={w} className="muted">{w}</p>)}
    </div>
  );
}

export default function Datasets() {
  const notify = useNotice();
  const [productFilter, setProductFilter] = useState("");
  const products = useLoad(() => api.products(), []);
  const { data: datasets, error, loading, reload } = useLoad(() => api.datasets(productFilter), [productFilter]);
  const [form, setForm] = useState({ product_id: "", name: "", description: "" });
  const [formError, setFormError] = useState(null);
  const [report, setReport] = useState(null);

  const create = async (e) => {
    e.preventDefault();
    setFormError(null);
    try {
      await api.createDataset({ ...form, product_id: Number(form.product_id) });
      setForm({ ...form, name: "", description: "" });
      notify("Dataset created");
      reload();
      products.reload();
    } catch (err) {
      setFormError(err);
    }
  };

  const remove = async (d) => {
    try {
      if (d.image_count > 0) {
        if (!window.confirm(`"${d.name}" contains ${d.image_count} image(s). Deleting it permanently removes those images and their files. Continue?`)) return;
        await api.deleteDataset(d.id, true);
      } else {
        await api.deleteDataset(d.id, false);
      }
      notify("Dataset deleted");
      reload();
      products.reload();
    } catch (err) {
      notify(err.message, "error");
    }
  };

  const run = async (d, kind) => {
    try {
      const data = kind === "consistency" ? await api.consistency(d.id) : await api.splitPreview(d.id);
      setReport({ id: d.id, kind, data });
    } catch (err) {
      notify(err.message, "error");
    }
  };

  return (
    <div className="stack">
      <PageHead title="Datasets">A dataset is a named collection of images for one product, such as a production batch or shift.</PageHead>

      <form className="panel" onSubmit={create}>
        <h2 style={{ marginBottom: 12 }}>New dataset</h2>
        <div className="form-row">
          <label className="field">Product
            <select value={form.product_id} required onChange={(e) => setForm({ ...form, product_id: e.target.value })}>
              <option value="" disabled>Select a product</option>
              {products.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </select>
          </label>
          <label className="field">Name
            <input value={form.name} maxLength={100} required onChange={(e) => setForm({ ...form, name: e.target.value })} />
          </label>
          <label className="field">Description (optional)
            <input value={form.description} maxLength={1000} onChange={(e) => setForm({ ...form, description: e.target.value })} />
          </label>
          <div><button className="btn primary" type="submit">Create dataset</button></div>
        </div>
        {formError && <div style={{ marginTop: 12 }}><ErrorNote error={formError} /></div>}
      </form>

      <section className="panel">
        <div className="filters">
          <select aria-label="Filter by product" value={productFilter} onChange={(e) => setProductFilter(e.target.value)}>
            <option value="">All products</option>
            {products.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
        </div>
        <ErrorNote error={error} onRetry={reload} />
        {loading && !datasets && <p className="muted">Loading…</p>}
        {datasets?.length === 0 && <Empty title="No datasets">Create a dataset above to start uploading images.</Empty>}
        {datasets?.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead><tr><th>Dataset</th><th>Product</th><th className="right">Images</th><th>Created</th><th /></tr></thead>
              <tbody>
                {datasets.map((d) => (
                  <Fragment key={d.id}>
                    <tr>
                      <td><b>{d.name}</b><div className="muted">{d.description}</div></td>
                      <td>{d.product_name}</td>
                      <td className="right num">{d.image_count}</td>
                      <td className="muted">{formatDate(d.created_at)}</td>
                      <td>
                        <div className="actions" style={{ justifyContent: "flex-end" }}>
                          <button className="btn small primary" onClick={() => navigate("upload", { dataset: d.id })}>Upload</button>
                          <button className="btn small" onClick={() => navigate("gallery", { dataset: d.id })}>View images</button>
                          <button className="btn small" onClick={() => run(d, "consistency")}>Check files</button>
                          <button className="btn small" onClick={() => run(d, "split")}>Preview split</button>
                          <button className="btn small danger" onClick={() => remove(d)}>Delete</button>
                        </div>
                      </td>
                    </tr>
                    {report?.id === d.id && <tr><td colSpan={5}><Report report={report} /></td></tr>}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
