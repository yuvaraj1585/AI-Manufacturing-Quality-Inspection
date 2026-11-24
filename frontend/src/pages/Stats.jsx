import { useState } from "react";
import { api } from "../api.js";
import { formatBytes, STATUS_LABELS, useLoad } from "../hooks.js";
import { BarList, Empty, ErrorNote, LabelStrip, PageHead } from "../components/ui.jsx";

export default function Stats() {
  const products = useLoad(() => api.products(), []);
  const datasets = useLoad(() => api.datasets(), []);
  const [productId, setProductId] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const { data: s, error, loading, reload } = useLoad(
    () => api.stats({ product_id: productId, dataset_id: datasetId }),
    [productId, datasetId]
  );
  const options = (datasets.data ?? []).filter((d) => !productId || String(d.product_id) === productId);

  return (
    <div className="stack">
      <PageHead title="Dataset statistics">Counts, formats, resolutions and labelling progress for everything uploaded so far.</PageHead>

      <div className="filters">
        <select aria-label="Product" value={productId} onChange={(e) => { setProductId(e.target.value); setDatasetId(""); }}>
          <option value="">All products</option>
          {products.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
        <select aria-label="Dataset" value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
          <option value="">All datasets</option>
          {options.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
        </select>
      </div>

      <ErrorNote error={error} onRetry={reload} />
      {loading && !s && <p className="muted">Loading…</p>}
      {s && s.total_images === 0 && <section className="panel"><Empty title="No images in this selection">Upload images to see statistics.</Empty></section>}
      {s && s.total_images > 0 && (
        <>
          <div className="figures">
            <div className="figure"><b className="num">{s.total_images}</b><span>Images</span></div>
            <div className="figure"><b className="num">{formatBytes(s.total_size_bytes)}</b><span>Total size</span></div>
            <div className="figure"><b className="num">{s.dimensions.min_width}–{s.dimensions.max_width}</b><span>Width range (px)</span></div>
            <div className="figure"><b className="num">{s.dimensions.min_height}–{s.dimensions.max_height}</b><span>Height range (px)</span></div>
          </div>

          <section className="panel">
            <h2 style={{ marginBottom: 14 }}>Label status</h2>
            <LabelStrip counts={s.label_status_distribution} />
          </section>

          <div className="grid-2">
            <section className="panel">
              <h2 style={{ marginBottom: 14 }}>Image formats</h2>
              <BarList rows={Object.entries(s.format_distribution).map(([label, value]) => ({ label, value }))} />
            </section>
            <section className="panel">
              <h2 style={{ marginBottom: 14 }}>Most common resolutions</h2>
              <table>
                <thead><tr><th>Width × height</th><th className="right">Images</th></tr></thead>
                <tbody>
                  {s.dimensions.common_resolutions.map((r) => (
                    <tr key={`${r.width}x${r.height}`}><td className="num">{r.width} × {r.height}</td><td className="right num">{r.count}</td></tr>
                  ))}
                </tbody>
              </table>
              <p className="muted" style={{ marginTop: 10 }}>Average {s.dimensions.avg_width} × {s.dimensions.avg_height} px</p>
            </section>
          </div>

          <div className="grid-2">
            <section className="panel">
              <h2 style={{ marginBottom: 14 }}>Images per product</h2>
              <BarList rows={s.images_per_product.map((p) => ({ label: p.product_name, value: p.image_count }))} />
            </section>
            <section className="panel">
              <h2 style={{ marginBottom: 14 }}>Images per dataset</h2>
              {s.images_per_dataset.length === 0 ? <p className="muted">No datasets.</p> : (
                <BarList rows={s.images_per_dataset.map((d) => ({ label: d.dataset_name, value: d.image_count }))} />
              )}
            </section>
          </div>
        </>
      )}
    </div>
  );
}
