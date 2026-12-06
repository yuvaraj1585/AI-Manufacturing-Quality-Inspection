import { Fragment, useEffect, useState } from "react";
import { api, assetUrl } from "../api.js";
import { formatDate, navigate, useLoad, useNotice } from "../hooks.js";
import { formatPct } from "../utils.js";
import { BoxIcon, CheckCircleIcon, CloseIcon, CpuIcon, DatabaseIcon, ImageIcon, PlusIcon, ScanIcon, SearchIcon, TrashIcon, UploadIcon } from "../components/Icons.jsx";
import { ConfirmModal, Empty, ErrorNote, LoadingBlock, Modal, PageHead } from "../components/ui.jsx";

function Categories({ productId, onChanged }) {
  const notify = useNotice();
  const { data, error, reload } = useLoad(() => api.categories(productId), [productId]);
  const [newName, setNewName] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [catError, setCatError] = useState(null);
  const [editingCat, setEditingCat] = useState(null);
  const [confirmState, setConfirmState] = useState(null);
  const [confirmBusy, setConfirmBusy] = useState(false);

  const addCategory = async (e) => {
    e.preventDefault();
    setCatError(null);
    try {
      await api.createCategory(productId, { name: newName, description: newDesc, is_ok: false });
      setNewName("");
      setNewDesc("");
      notify("Defect category added");
      reload();
      onChanged?.();
    } catch (err) {
      setCatError(err);
    }
  };

  const saveCatEdit = async (e) => {
    e.preventDefault();
    try {
      await api.updateCategory(productId, editingCat.id, {
        name: editingCat.name,
        description: editingCat.description,
      });
      setEditingCat(null);
      notify("Category updated");
      reload();
      onChanged?.();
    } catch (err) {
      notify(err.message, "error");
    }
  };

  const handleConfirmDelete = async () => {
    if (!confirmState) return;
    setConfirmBusy(true);
    try {
      await api.deleteCategory(productId, confirmState.cat.id, confirmState.force);
      notify(confirmState.force ? "Category and referencing annotations deleted" : "Category deleted");
      setConfirmState(null);
      reload();
      onChanged?.();
    } catch (err) {
      if (err.code === "category_in_use" && !confirmState.force) {
        setConfirmState({ cat: confirmState.cat, force: true, message: `${err.message} Delete this category and remove its bounding-box annotations?` });
      } else {
        notify(err.message, "error");
        setConfirmState(null);
      }
    } finally {
      setConfirmBusy(false);
    }
  };

  if (error) return <ErrorNote error={error} onRetry={reload} />;
  if (!data) return <LoadingBlock text="Loading categories…" />;

  return (
    <div style={{ display: "grid", gap: 12 }}>
      <div className="chips">
        {data.map((c) => (
          <span
            key={c.id}
            className={`chip ${c.is_ok ? "ok" : ""}`}
            style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
            title={c.description || undefined}
          >
            <i className={c.is_ok ? "c-labelled" : "c-unlabelled"} />
            <span>{c.name}</span>
            {c.is_ok ? (
              <>
                <span className="muted" style={{ fontSize: "0.74rem" }}>(default OK)</span>
                <button
                  type="button"
                  className="icon-btn-inline"
                  onClick={() => setEditingCat({ id: c.id, name: c.name, description: c.description || "", is_ok: true })}
                  aria-label={`Edit ${c.name}`}
                  title="Edit OK category description"
                >
                  ✎
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="icon-btn-inline"
                  onClick={() => setEditingCat({ id: c.id, name: c.name, description: c.description || "", is_ok: false })}
                  aria-label={`Edit ${c.name}`}
                  title="Edit category"
                >
                  ✎
                </button>
                <button
                  type="button"
                  className="icon-btn-inline"
                  onClick={() => setConfirmState({
                    cat: c,
                    force: false,
                    message: `Delete defect category "${c.name}"?`,
                  })}
                  aria-label={`Delete ${c.name}`}
                  title="Delete category"
                >
                  <CloseIcon size={12} />
                </button>
              </>
            )}
          </span>
        ))}
      </div>

      {editingCat && (
        <form onSubmit={saveCatEdit} className="form-row" style={{ alignItems: "flex-end" }}>
          <label className="field">Edit category name
            <input
              value={editingCat.name}
              maxLength={100}
              required
              disabled={editingCat.is_ok}
              onChange={(e) => setEditingCat({ ...editingCat, name: e.target.value })}
            />
          </label>
          <label className="field">Description
            <input
              value={editingCat.description}
              maxLength={500}
              onChange={(e) => setEditingCat({ ...editingCat, description: e.target.value })}
            />
          </label>
          <div className="actions">
            <button className="btn small primary" type="submit">Save</button>
            <button className="btn small" type="button" onClick={() => setEditingCat(null)}>Cancel</button>
          </div>
        </form>
      )}

      <form onSubmit={addCategory} className="form-row" style={{ alignItems: "flex-end" }}>
        <label className="field">New defect category
          <input
            value={newName}
            maxLength={100}
            required
            placeholder="e.g. Surface Crack, Dent, Corrosion, Defective"
            onChange={(e) => setNewName(e.target.value)}
          />
        </label>
        <label className="field">Description (optional)
          <input
            value={newDesc}
            maxLength={500}
            placeholder="Visual criteria for this defect"
            onChange={(e) => setNewDesc(e.target.value)}
          />
        </label>
        <div>
          <button className="btn small primary" type="submit">
            <PlusIcon size={14} /> Add defect
          </button>
        </div>
      </form>
      {catError && <ErrorNote error={catError} />}

      <ConfirmModal
        open={Boolean(confirmState)}
        title={confirmState?.force ? "Category is in use" : "Delete defect category"}
        message={confirmState?.message}
        confirmLabel={confirmState?.force ? "Delete category & annotations" : "Delete category"}
        busy={confirmBusy}
        onConfirm={handleConfirmDelete}
        onCancel={() => setConfirmState(null)}
      />
    </div>
  );
}

function ProductDetailModal({ product, onClose, onChanged }) {
  const [details, setDetails] = useState({ loading: true, error: null, datasets: [], models: [], categories: [], stats: null });

  const loadDetails = () => {
    setDetails((s) => ({ ...s, loading: true, error: null }));
    Promise.all([
      api.datasets(product.id),
      api.models(product.id),
      api.categories(product.id),
      api.stats({ product_id: product.id }),
    ])
      .then(([datasets, models, categories, stats]) => {
        setDetails({ loading: false, error: null, datasets, models, categories, stats });
      })
      .catch((error) => setDetails((s) => ({ ...s, loading: false, error })));
  };

  useEffect(() => {
    loadDetails();
  }, [product.id]);

  return (
    <Modal label={`Product details: ${product.name}`} onClose={onClose}>
      <div className="annotation-modal-head">
        <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
          {product.image_url ? (
            <img
              src={assetUrl(product.image_url)}
              alt={product.name}
              style={{ width: 56, height: 56, objectFit: "cover", borderRadius: 8, border: "1px solid var(--line)" }}
            />
          ) : (
            <div className="figure-icon" style={{ width: 56, height: 56, borderRadius: 8 }}>
              <BoxIcon size={24} />
            </div>
          )}
          <div>
            <h2>{product.name}</h2>
            <p className="muted">
              SKU: <b>{product.sku || "—"}</b> · Slug: <code>{product.slug}</code>
            </p>
          </div>
        </div>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
          <CloseIcon size={16} />
        </button>
      </div>

      <div className="stack">
        {product.description && (
          <p className="muted" style={{ fontSize: "0.92rem" }}>{product.description}</p>
        )}

        <div className="report-metrics">
          <div className="report-metric">
            <span>Total images</span>
            <b className="num">{(product.image_count ?? 0).toLocaleString()}</b>
          </div>
          <div className="report-metric">
            <span>Uploaded images</span>
            <b className="num">{(product.uploaded_image_count ?? 0).toLocaleString()}</b>
          </div>
          <div className="report-metric">
            <span>Filesystem images</span>
            <b className="num">{(product.filesystem_image_count ?? 0).toLocaleString()}</b>
          </div>
          <div className="report-metric">
            <span>Datasets</span>
            <b className="num">{product.dataset_count ?? 0}</b>
          </div>
          <div className="report-metric">
            <span>Trained models</span>
            <b className="num">{product.model_count ?? 0}</b>
          </div>
          <div className="report-metric">
            <span>Inspections</span>
            <b className="num">{details.stats?.inspection_summary?.total ?? 0}</b>
          </div>
        </div>

        <div className="report-card">
          <div className="report-head">
            <b>Defect &amp; OK categories</b>
            <span className="muted" style={{ fontSize: "0.82rem" }}>Independent per-product classes</span>
          </div>
          <Categories productId={product.id} onChanged={() => { loadDetails(); onChanged(); }} />
        </div>

        {details.loading ? (
          <LoadingBlock text="Loading associated datasets and models…" />
        ) : details.error ? (
          <ErrorNote error={details.error} onRetry={loadDetails} />
        ) : (
          <div className="grid-2">
            <div className="report-card">
              <div className="report-head">
                <b>Associated datasets ({details.datasets.length})</b>
                <button className="btn small" onClick={() => { onClose(); navigate("datasets"); }}>
                  <DatabaseIcon size={13} /> Manage
                </button>
              </div>
              {details.datasets.length === 0 ? (
                <p className="muted">No datasets yet for this product.</p>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr><th>Name</th><th>Source</th><th className="right">Images</th></tr>
                    </thead>
                    <tbody>
                      {details.datasets.map((d) => (
                        <tr key={d.id}>
                          <td>
                            <a href={`#/gallery?dataset=${d.id}`} onClick={onClose}><b>{d.name}</b></a>
                          </td>
                          <td>
                            <span className={`chip ${d.source_type === "filesystem" ? "ok" : ""}`}>
                              {d.source_type === "filesystem" ? "Filesystem" : "Uploaded"}
                            </span>
                          </td>
                          <td className="right num">{d.image_count.toLocaleString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <div className="report-card">
              <div className="report-head">
                <b>Associated models ({details.models.length})</b>
                <button className="btn small" onClick={() => { onClose(); navigate("models", { product: product.id }); }}>
                  <CpuIcon size={13} /> Manage
                </button>
              </div>
              {details.models.length === 0 ? (
                <p className="muted">No trained models yet for this product.</p>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr><th>Model</th><th>Status</th><th className="right">Val Acc</th><th className="right">Test Acc</th></tr>
                    </thead>
                    <tbody>
                      {details.models.map((m) => (
                        <tr key={m.id}>
                          <td><b>{m.name}</b> <span className="muted">v{m.version}</span></td>
                          <td>
                            {m.is_active ? (
                              <span className="chip ok"><CheckCircleIcon size={12} /> Active</span>
                            ) : (
                              <span className="chip">Inactive</span>
                            )}
                          </td>
                          <td className="right num">{m.val_accuracy != null ? formatPct(m.val_accuracy) : "–"}</td>
                          <td className="right num">{m.test_accuracy != null ? formatPct(m.test_accuracy) : "–"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}

        <div className="actions" style={{ justifyContent: "space-between", paddingTop: 6, borderTop: "1px solid var(--line)" }}>
          <span className="muted" style={{ fontSize: "0.82rem" }}>Created {formatDate(product.created_at)}</span>
          <div className="actions">
            <button className="btn small" onClick={() => { onClose(); navigate("gallery"); }}>
              <ImageIcon size={13} /> View gallery
            </button>
            <button className="btn small primary" onClick={() => { onClose(); navigate("inspect", { product: product.id }); }}>
              <ScanIcon size={13} /> Run inspection
            </button>
          </div>
        </div>
      </div>
    </Modal>
  );
}

export default function Products() {
  const notify = useNotice();
  const [search, setSearch] = useState("");
  const { data: products, error, loading, reload } = useLoad(() => api.products(search), [search]);
  const [form, setForm] = useState({ name: "", description: "", sku: "", image_url: "" });
  const [formError, setFormError] = useState(null);
  const [editing, setEditing] = useState(null);
  const [editPhoto, setEditPhoto] = useState(null);
  const [editBusy, setEditBusy] = useState(false);
  const [open, setOpen] = useState(null);
  const [detailProduct, setDetailProduct] = useState(null);
  const [confirmDelete, setConfirmDelete] = useState(null);
  const [deleteBusy, setDeleteBusy] = useState(false);

  const create = async (e) => {
    e.preventDefault();
    setFormError(null);
    try {
      const created = await api.createProduct({
        name: form.name,
        description: form.description,
        sku: form.sku.trim() || null,
        image_url: form.image_url.trim() || null,
      });
      setForm({ name: "", description: "", sku: "", image_url: "" });
      setOpen(created.id);
      notify("Product created — add its defect categories below");
      reload();
    } catch (err) {
      setFormError(err);
    }
  };

  const saveEdit = async (e) => {
    e.preventDefault();
    setEditBusy(true);
    try {
      await api.updateProduct(editing.id, {
        name: editing.name,
        description: editing.description,
        sku: editing.sku?.trim() || null,
        image_url: editing.image_url?.trim() || null,
      });
      if (editPhoto) {
        await api.uploadProductImage(editing.id, editPhoto);
      }
      setEditing(null);
      setEditPhoto(null);
      notify("Product updated");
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
      await api.deleteProduct(confirmDelete.id);
      if (open === confirmDelete.id) setOpen(null);
      notify("Product deleted");
      setConfirmDelete(null);
      reload();
    } catch (err) {
      notify(err.message, "error");
      setConfirmDelete(null);
    } finally {
      setDeleteBusy(false);
    }
  };

  return (
    <div className="stack">
      <PageHead title="Products">
        Manage manufactured products, SKU metadata, product photos, associated datasets and models, and independent OK/defect categories.
      </PageHead>

      <form className="panel" onSubmit={create}>
        <div className="panel-head">
          <h2>New product</h2>
        </div>
        <div className="form-row">
          <label className="field">Name
            <input
              value={form.name}
              maxLength={100}
              required
              placeholder="e.g. Car Tyre Rim, Brake Disc, Steel Pipe"
              onChange={(e) => setForm({ ...form, name: e.target.value })}
            />
          </label>
          <label className="field">SKU / ID (optional)
            <input
              value={form.sku}
              maxLength={64}
              placeholder="e.g. RIM-ALU-18"
              onChange={(e) => setForm({ ...form, sku: e.target.value })}
            />
          </label>
          <label className="field">Description (optional)
            <input
              value={form.description}
              maxLength={1000}
              placeholder="Component inspection scope"
              onChange={(e) => setForm({ ...form, description: e.target.value })}
            />
          </label>
          <label className="field">Image URL (optional)
            <input
              value={form.image_url}
              maxLength={500}
              placeholder="https://... or upload after creation"
              onChange={(e) => setForm({ ...form, image_url: e.target.value })}
            />
          </label>
          <div>
            <button className="btn primary" type="submit">
              <PlusIcon size={15} /> Create product
            </button>
          </div>
        </div>
        {formError && <div style={{ marginTop: 12 }}><ErrorNote error={formError} /></div>}
      </form>

      <section className="panel">
        <div className="panel-head" style={{ gap: 12, flexWrap: "wrap" }}>
          <h2>Product catalog</h2>
          <label className="field" style={{ minWidth: 240, margin: 0 }}>
            <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
              <SearchIcon size={14} style={{ position: "absolute", left: 10, opacity: 0.6 }} />
              <input
                value={search}
                placeholder="Search by name, SKU, or description…"
                style={{ paddingLeft: 30 }}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
          </label>
        </div>
        <ErrorNote error={error} onRetry={reload} />
        {loading && !products && <LoadingBlock text="Loading products…" />}
        {products?.length === 0 && (
          <Empty title={search ? "No matching products" : "No products yet"}>
            {search
              ? "Try a different search term or clear the filter."
              : "Create your first manufactured product above (e.g. Car Tyre Rim, Brake Disc, Steel Pipe, Engine Piston) to start defining defect categories and datasets."}
          </Empty>
        )}
        {products?.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Product</th>
                  <th>SKU</th>
                  <th className="right">Categories</th>
                  <th className="right">Datasets</th>
                  <th className="right">Images</th>
                  <th>Active model</th>
                  <th>Created</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {products.map((p) => (
                  <Fragment key={p.id}>
                    <tr>
                      <td>
                        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                          {p.image_url ? (
                            <img
                              src={assetUrl(p.image_url)}
                              alt={p.name}
                              style={{ width: 36, height: 36, objectFit: "cover", borderRadius: 6, border: "1px solid var(--line)" }}
                            />
                          ) : (
                            <span className="figure-icon" style={{ width: 36, height: 36, borderRadius: 6 }}>
                              <BoxIcon size={17} />
                            </span>
                          )}
                          <div>
                            <b>{p.name}</b>
                            {p.description && (
                              <div className="muted" style={{ fontSize: "0.84rem" }}>{p.description}</div>
                            )}
                          </div>
                        </div>
                      </td>
                      <td className="muted" style={{ fontSize: "0.85rem" }}>{p.sku || "—"}</td>
                      <td className="right num">{p.category_count ?? 0}</td>
                      <td className="right num">{p.dataset_count}</td>
                      <td className="right num" title={`Uploaded: ${p.uploaded_image_count ?? 0} · Filesystem: ${p.filesystem_image_count ?? 0}`}>
                        {(p.image_count ?? 0).toLocaleString()}
                      </td>
                      <td>
                        {p.active_model_name ? (
                          <span className="chip ok">
                            {p.active_model_name} v{p.active_model_version}
                          </span>
                        ) : (
                          <span className="muted" style={{ fontSize: "0.84rem" }}>None ({p.model_count ?? 0} total)</span>
                        )}
                      </td>
                      <td className="muted" style={{ fontSize: "0.85rem" }}>{formatDate(p.created_at)}</td>
                      <td>
                        <div className="actions" style={{ justifyContent: "flex-end" }}>
                          <button className="btn small" onClick={() => setDetailProduct(p)}>
                            Details
                          </button>
                          <button className="btn small" onClick={() => setOpen(open === p.id ? null : p.id)}>
                            {open === p.id ? "Hide categories" : "Categories"}
                          </button>
                          <button
                            className="btn small"
                            onClick={() => {
                              setEditPhoto(null);
                              setEditing({ ...p, sku: p.sku || "", image_url: p.image_url || "" });
                            }}
                          >
                            Edit
                          </button>
                          <button className="btn small danger" onClick={() => setConfirmDelete(p)} aria-label={`Delete ${p.name}`}>
                            <TrashIcon size={14} /> Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                    {open === p.id && (
                      <tr>
                        <td colSpan={8} style={{ background: "var(--panel-subtle)" }}>
                          <div style={{ display: "grid", gap: 8 }}>
                            <span className="muted" style={{ fontSize: "0.8rem", fontWeight: 600 }}>
                              DEFECT &amp; OK CATEGORIES FOR {p.name.toUpperCase()}
                            </span>
                            <Categories productId={p.id} onChanged={reload} />
                          </div>
                        </td>
                      </tr>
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
            <div className="annotation-modal-head" style={{ marginBottom: 4 }}>
              <h2>Edit product</h2>
              <button type="button" className="icon-btn" onClick={() => setEditing(null)} aria-label="Close">
                <CloseIcon size={16} />
              </button>
            </div>
            <label className="field">Name
              <input value={editing.name} maxLength={100} required onChange={(e) => setEditing({ ...editing, name: e.target.value })} />
            </label>
            <label className="field">SKU / ID (optional)
              <input value={editing.sku || ""} maxLength={64} onChange={(e) => setEditing({ ...editing, sku: e.target.value })} />
            </label>
            <label className="field">Image URL (optional)
              <input value={editing.image_url || ""} maxLength={500} onChange={(e) => setEditing({ ...editing, image_url: e.target.value })} />
            </label>
            <label className="field">Or upload a product photo (JPG, PNG, WEBP)
              <input
                type="file"
                accept=".jpg,.jpeg,.png,.webp"
                onChange={(e) => setEditPhoto(e.target.files?.[0] || null)}
              />
            </label>
            <label className="field">Description
              <textarea rows={3} value={editing.description} maxLength={1000} onChange={(e) => setEditing({ ...editing, description: e.target.value })} />
            </label>
            <div className="actions">
              <button className="btn primary" type="submit" disabled={editBusy}>
                <UploadIcon size={14} /> {editBusy ? "Saving…" : "Save changes"}
              </button>
              <button className="btn" type="button" onClick={() => setEditing(null)}>Cancel</button>
            </div>
          </form>
        </Modal>
      )}

      {detailProduct && (
        <ProductDetailModal
          product={detailProduct}
          onClose={() => setDetailProduct(null)}
          onChanged={reload}
        />
      )}

      <ConfirmModal
        open={Boolean(confirmDelete)}
        title="Delete product"
        message={
          confirmDelete
            ? `Delete "${confirmDelete.name}"? This is only allowed when it has no datasets, trained models, or inspection records.`
            : ""
        }
        confirmLabel="Delete product"
        busy={deleteBusy}
        onConfirm={handleDelete}
        onCancel={() => setConfirmDelete(null)}
      />
    </div>
  );
}
