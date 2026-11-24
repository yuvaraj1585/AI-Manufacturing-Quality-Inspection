import { Fragment, useState } from "react";
import { api } from "../api.js";
import { formatDate, useLoad, useNotice } from "../hooks.js";
import { Empty, ErrorNote, Modal, PageHead } from "../components/ui.jsx";

function Categories({ productId }) {
  const { data, error } = useLoad(() => api.categories(productId), [productId]);
  if (error) return <ErrorNote error={error} />;
  if (!data) return <span className="muted">Loading…</span>;
  return (
    <div className="chips">
      {data.map((c) => (
        <span key={c.id} className={`chip ${c.is_ok ? "ok" : ""}`}>{c.name}</span>
      ))}
    </div>
  );
}

export default function Products() {
  const notify = useNotice();
  const { data: products, error, loading, reload } = useLoad(() => api.products(), []);
  const [form, setForm] = useState({ name: "", description: "" });
  const [formError, setFormError] = useState(null);
  const [editing, setEditing] = useState(null);
  const [open, setOpen] = useState(null);

  const create = async (e) => {
    e.preventDefault();
    setFormError(null);
    try {
      await api.createProduct(form);
      setForm({ name: "", description: "" });
      notify("Product created");
      reload();
    } catch (err) {
      setFormError(err);
    }
  };

  const saveEdit = async (e) => {
    e.preventDefault();
    try {
      await api.updateProduct(editing.id, { name: editing.name, description: editing.description });
      setEditing(null);
      notify("Product updated");
      reload();
    } catch (err) {
      notify(err.message, "error");
    }
  };

  const remove = async (p) => {
    if (!window.confirm(`Delete "${p.name}"? This is only possible when it has no datasets or images.`)) return;
    try {
      await api.deleteProduct(p.id);
      notify("Product deleted");
      reload();
    } catch (err) {
      notify(err.message, "error");
    }
  };

  return (
    <div className="stack">
      <PageHead title="Products">
        Each product has its own datasets and defect categories. Add a product before uploading its images.
      </PageHead>

      <form className="panel" onSubmit={create}>
        <h2 style={{ marginBottom: 12 }}>New product</h2>
        <div className="form-row">
          <label className="field">Name
            <input value={form.name} maxLength={100} required onChange={(e) => setForm({ ...form, name: e.target.value })} />
          </label>
          <label className="field">Description (optional)
            <input value={form.description} maxLength={1000} onChange={(e) => setForm({ ...form, description: e.target.value })} />
          </label>
          <div><button className="btn primary" type="submit">Create product</button></div>
        </div>
        {formError && <div style={{ marginTop: 12 }}><ErrorNote error={formError} /></div>}
      </form>

      <section className="panel">
        <ErrorNote error={error} onRetry={reload} />
        {loading && !products && <p className="muted">Loading…</p>}
        {products?.length === 0 && <Empty title="No products">Create one above.</Empty>}
        {products?.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Product</th><th className="right">Datasets</th><th className="right">Images</th><th>Created</th><th /></tr>
              </thead>
              <tbody>
                {products.map((p) => (
                  <Fragment key={p.id}>
                    <tr>
                      <td><b>{p.name}</b><div className="muted">{p.description}</div></td>
                      <td className="right num">{p.dataset_count}</td>
                      <td className="right num">{p.image_count}</td>
                      <td className="muted">{formatDate(p.created_at)}</td>
                      <td>
                        <div className="actions" style={{ justifyContent: "flex-end" }}>
                          <button className="btn small" onClick={() => setOpen(open === p.id ? null : p.id)}>
                            {open === p.id ? "Hide categories" : "Categories"}
                          </button>
                          <button className="btn small" onClick={() => setEditing({ ...p })}>Edit</button>
                          <button className="btn small danger" onClick={() => remove(p)}>Delete</button>
                        </div>
                      </td>
                    </tr>
                    {open === p.id && (
                      <tr><td colSpan={5}><Categories productId={p.id} /></td></tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {editing && (
        <Modal label="Edit product" onClose={() => setEditing(null)}>
          <form onSubmit={saveEdit} className="stack">
            <h2>Edit product</h2>
            <label className="field">Name
              <input value={editing.name} maxLength={100} required onChange={(e) => setEditing({ ...editing, name: e.target.value })} />
            </label>
            <label className="field">Description
              <textarea rows={3} value={editing.description} maxLength={1000} onChange={(e) => setEditing({ ...editing, description: e.target.value })} />
            </label>
            <div className="actions">
              <button className="btn primary" type="submit">Save changes</button>
              <button className="btn" type="button" onClick={() => setEditing(null)}>Cancel</button>
            </div>
          </form>
        </Modal>
      )}
    </div>
  );
}
