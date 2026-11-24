import { api } from "../api.js";
import { formatBytes, navigate, useLoad } from "../hooks.js";
import { Empty, ErrorNote, LabelStrip, PageHead } from "../components/ui.jsx";

const NEXT_STAGES = [
  ["Image annotation", "Draw defect boxes and assign defect types"],
  ["YOLO training", "Train detection models per product"],
  ["Defect inspection", "Classify OK / NG with defect type and location"],
];

export default function Dashboard() {
  const { data: stats, error, loading, reload } = useLoad(() => api.stats(), []);

  if (error) return <ErrorNote error={error} onRetry={reload} />;
  if (loading && !stats) return <p className="muted">Loading overview…</p>;

  const noImages = stats.total_images === 0;
  return (
    <div className="stack">
      <PageHead title="Inspection dashboard">
        Image collection status for every product. Detection and training arrive in the next stages.
      </PageHead>

      <div className="figures">
        <div className="figure"><b className="num">{stats.products}</b><span>Products</span></div>
        <div className="figure"><b className="num">{stats.datasets}</b><span>Datasets</span></div>
        <div className="figure"><b className="num">{stats.total_images}</b><span>Images uploaded</span></div>
        <div className="figure"><b className="num">{formatBytes(stats.total_size_bytes)}</b><span>Stored on disk</span></div>
      </div>

      <section className="panel">
        <div className="panel-head">
          <h2>Labelling progress</h2>
          <a href="#/gallery">Open gallery</a>
        </div>
        {noImages ? (
          <Empty title="No images yet">
            <p>Create a dataset, then upload your first images.</p>
            <p style={{ marginTop: 12 }} className="actions" >
              <button className="btn" onClick={() => navigate("datasets")}>Go to datasets</button>
              <button className="btn primary" onClick={() => navigate("upload")}>Upload images</button>
            </p>
          </Empty>
        ) : (
          <LabelStrip counts={stats.label_status_distribution} />
        )}
      </section>

      <div className="grid-2">
        <section className="panel">
          <h2 style={{ marginBottom: 12 }}>Images per product</h2>
          <table>
            <tbody>
              {stats.images_per_product.map((p) => (
                <tr key={p.product_id}><td>{p.product_name}</td><td className="right num">{p.image_count}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
        <section className="panel">
          <h2 style={{ marginBottom: 12 }}>Images per dataset</h2>
          {stats.images_per_dataset.length === 0 ? (
            <p className="muted">No datasets yet.</p>
          ) : (
            <table>
              <tbody>
                {stats.images_per_dataset.map((d) => (
                  <tr key={d.dataset_id}>
                    <td>{d.dataset_name}<div className="muted" style={{ fontSize: "0.85rem" }}>{d.product_name}</div></td>
                    <td className="right num">{d.image_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>

      <section className="panel">
        <h2 style={{ marginBottom: 6 }}>Not built yet</h2>
        <p className="muted" style={{ marginBottom: 12 }}>These stages are planned and have no functionality in this version.</p>
        <table>
          <tbody>
            {NEXT_STAGES.map(([name, what]) => (
              <tr key={name}><td>{name}</td><td className="muted">{what}</td></tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
