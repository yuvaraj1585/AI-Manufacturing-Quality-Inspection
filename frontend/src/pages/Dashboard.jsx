import { api, assetUrl } from "../api.js";
import { formatBytes, formatDate, navigate, useLoad } from "../hooks.js";
import { formatPct, statusLabel } from "../utils.js";
import {
  AlertIcon,
  BoxIcon,
  CheckCircleIcon,
  CpuIcon,
  DatabaseIcon,
  HardDriveIcon,
  ImageIcon,
  ScanIcon,
  UploadIcon,
} from "../components/Icons.jsx";
import {
  BarList,
  Empty,
  ErrorNote,
  LabelStrip,
  LineChart,
  LoadingBlock,
  PageHead,
  RatioBar,
  SplitStrip,
  StatCard,
} from "../components/ui.jsx";

export default function Dashboard() {
  const { data: stats, error, loading, reload } = useLoad(() => api.stats(), []);

  if (error) return <ErrorNote error={error} onRetry={reload} />;
  if (loading && !stats) return <LoadingBlock text="Loading inspection platform overview…" />;

  const noProducts = stats.products === 0;
  const noImages = stats.total_images === 0;
  const inspSummary = stats.inspection_summary ?? { total: 0, ok_count: 0, ng_count: 0 };
  const splits = stats.split_distribution ?? { train: 0, val: 0, test: 0 };
  const classRows = Object.entries(stats.class_distribution ?? {}).map(([label, value]) => ({
    label,
    value,
    color: label.toLowerCase() === "good" || label.toLowerCase() === "ok" ? "var(--ok)" : "var(--ng)",
  }));
  const activeEval = (stats.model_evaluations ?? []).find((m) => m.is_active) || (stats.model_evaluations ?? [])[0];

  return (
    <div className="stack">
      <PageHead
        title="Inspection dashboard"
        actions={
          <div className="actions">
            <button className="btn" onClick={() => navigate("products")}>
              <BoxIcon size={15} /> Products
            </button>
            <button className="btn" onClick={() => navigate("datasets")}>
              <DatabaseIcon size={15} /> Datasets
            </button>
            <button className="btn" onClick={() => navigate("models")}>
              <CpuIcon size={15} /> Models
            </button>
            <button className="btn" onClick={() => navigate("upload")}>
              <UploadIcon size={15} /> Upload images
            </button>
            <button className="btn primary" onClick={() => navigate("inspect")}>
              <ScanIcon size={15} /> Inspect image
            </button>
          </div>
        }
      >
        Multi-product quality inspection overview across registered datasets, trained YOLO models, and live inspection history.
      </PageHead>

      {noProducts && (
        <section className="panel">
          <Empty title="Welcome — Create your first product">
            <p>
              No manufactured products are configured yet. Add your first product (for example: Car Tyre Rim, Brake Disc, or Steel Pipe) and define its defect categories.
            </p>
            <p className="actions" style={{ justifyContent: "center", marginTop: 14 }}>
              <button className="btn primary" onClick={() => navigate("products")}>
                Create first product
              </button>
            </p>
          </Empty>
        </section>
      )}

      <div className="figures">
        <StatCard
          label="Products"
          value={(stats.products ?? 0).toLocaleString()}
          icon={BoxIcon}
          sub={`${stats.defect_categories ?? 0} total categories`}
        />
        <StatCard
          label="Datasets"
          value={(stats.datasets ?? 0).toLocaleString()}
          icon={DatabaseIcon}
          sub={`${stats.filesystem_datasets ?? 0} filesystem · ${stats.uploaded_datasets ?? 0} uploaded`}
        />
        <StatCard
          label="Uploaded images"
          value={(stats.uploaded_images ?? 0).toLocaleString()}
          icon={UploadIcon}
          sub="Annotated web uploads"
        />
        <StatCard
          label="Filesystem images"
          value={(stats.filesystem_images ?? 0).toLocaleString()}
          icon={ImageIcon}
          sub={`Total on disk: ${formatBytes(stats.total_size_bytes)}`}
        />
        <StatCard
          label="Trained models"
          value={(stats.trained_models ?? 0).toLocaleString()}
          icon={CpuIcon}
          sub={`${stats.active_models ?? 0} active model(s)`}
        />
        <StatCard
          label="Total inspections"
          value={inspSummary.total.toLocaleString()}
          icon={ScanIcon}
          sub="Saved inference records"
        />
        <StatCard
          label="GOOD inspections"
          value={inspSummary.ok_count.toLocaleString()}
          icon={CheckCircleIcon}
          tone="ok"
          sub={inspSummary.total ? `${((inspSummary.ok_count / inspSummary.total) * 100).toFixed(1)}% pass rate` : "No inspections yet"}
        />
        <StatCard
          label="DEFECTIVE inspections"
          value={inspSummary.ng_count.toLocaleString()}
          icon={AlertIcon}
          tone="ng"
          sub={inspSummary.total ? `${((inspSummary.ng_count / inspSummary.total) * 100).toFixed(1)}% defect rate` : "No defects flagged"}
        />
      </div>

      <div className="grid-2">
        <section className="panel stack">
          <div className="panel-head">
            <div>
              <h2>Dataset split distribution</h2>
              <span className="muted" style={{ fontSize: "0.85rem" }}>
                Train / Validation / Test split counts across registered filesystem datasets
              </span>
            </div>
            <a className="btn small" href="#/datasets">Manage datasets</a>
          </div>
          {noImages ? (
            <Empty title="No images yet">
              <p>Create or register a dataset to view split counts.</p>
            </Empty>
          ) : (
            <>
              <SplitStrip splits={splits} />
              <div className="report-metrics">
                <div className="report-metric"><span>Total images</span><b className="num">{stats.total_images.toLocaleString()}</b></div>
                <div className="report-metric"><span>Training</span><b className="num">{(splits.train ?? 0).toLocaleString()}</b></div>
                <div className="report-metric"><span>Validation</span><b className="num">{(splits.val ?? 0).toLocaleString()}</b></div>
                <div className="report-metric"><span>Testing</span><b className="num">{(splits.test ?? 0).toLocaleString()}</b></div>
              </div>
              <LabelStrip counts={stats.label_status_distribution} />
            </>
          )}
        </section>

        <section className="panel stack">
          <div className="panel-head">
            <div>
              <h2>Class &amp; inspection breakdown</h2>
              <span className="muted" style={{ fontSize: "0.85rem" }}>
                Dataset class balance and GOOD vs DEFECTIVE inspection results
              </span>
            </div>
            <a className="btn small" href="#/stats">Full statistics</a>
          </div>
          {classRows.length > 0 ? (
            <div>
              <div className="muted" style={{ fontSize: "0.82rem", marginBottom: 6 }}>Dataset class counts</div>
              <RatioBar items={classRows} />
            </div>
          ) : (
            <p className="muted">No labelled class counts yet.</p>
          )}
          <div style={{ paddingTop: 10, borderTop: "1px solid var(--line)" }}>
            <div className="muted" style={{ fontSize: "0.82rem", marginBottom: 6 }}>Live inspection outcomes</div>
            {inspSummary.total > 0 ? (
              <RatioBar
                items={[
                  { label: "GOOD (OK)", value: inspSummary.ok_count, color: "var(--ok)" },
                  { label: "DEFECTIVE (NG)", value: inspSummary.ng_count, color: "var(--ng)" },
                ]}
              />
            ) : (
              <p className="muted">Run an inspection to see pass/defect breakdown.</p>
            )}
          </div>
          {activeEval && (
            <div className="report-metrics" style={{ paddingTop: 10, borderTop: "1px solid var(--line)" }}>
              <div className="report-metric">
                <span>Active model</span>
                <b>{activeEval.name} v{activeEval.version}</b>
              </div>
              <div className="report-metric">
                <span>Validation acc</span>
                <b className="num">
                  {activeEval.validation?.val_accuracy != null ? `${(activeEval.validation.val_accuracy * 100).toFixed(1)}%` : "–"}
                </b>
              </div>
              <div className="report-metric">
                <span>Independent test acc</span>
                <b className="num">
                  {activeEval.test_evaluation?.test_accuracy != null ? `${(activeEval.test_evaluation.test_accuracy * 100).toFixed(2)}%` : "–"}
                </b>
              </div>
            </div>
          )}
        </section>
      </div>

      <div className="grid-2">
        <section className="panel">
          <div className="panel-head">
            <h2>Images per product &amp; dataset</h2>
            <a className="btn small" href="#/gallery">Open gallery</a>
          </div>
          {stats.images_per_product.length === 0 ? (
            <p className="muted">No products yet.</p>
          ) : (
            <div className="stack">
              <BarList rows={stats.images_per_product.map((p) => ({ label: p.product_name, value: p.image_count }))} />
              {stats.images_per_dataset.length > 0 && (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr><th>Dataset</th><th className="right">Images</th></tr>
                    </thead>
                    <tbody>
                      {stats.images_per_dataset.map((d) => (
                        <tr key={d.dataset_id}>
                          <td>
                            <a href={`#/gallery?dataset=${d.dataset_id}`}><b>{d.dataset_name}</b></a>
                            <div className="muted" style={{ fontSize: "0.82rem" }}>{d.product_name}</div>
                          </td>
                          <td className="right num">{d.image_count.toLocaleString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </section>

        <section className="panel">
          <div className="panel-head">
            <h2>Inspection trend</h2>
            <a className="btn small primary" href="#/inspect">Run inspection</a>
          </div>
          {(stats.inspection_trends ?? []).length > 0 ? (
            <LineChart
              data={stats.inspection_trends}
              xKey="date"
              xLabel="Date"
              yFormat={(v) => String(Math.round(v))}
              yMin={0}
              series={[
                { key: "ok_count", label: "GOOD (OK)", color: "var(--ok)" },
                { key: "ng_count", label: "DEFECTIVE (NG)", color: "var(--ng)" },
                { key: "total", label: "Total", color: "var(--gauge)" },
              ]}
            />
          ) : (
            <Empty title="No inspection trend data yet">
              <p>Run inspections to track daily GOOD and DEFECTIVE inspection trends.</p>
            </Empty>
          )}
        </section>
      </div>

      <section className="panel">
        <div className="panel-head">
          <div>
            <h2>Recent inspection activity</h2>
            <span className="muted" style={{ fontSize: "0.85rem" }}>Latest quality inspection results recorded in SQLite</span>
          </div>
          <a className="btn small" href="#/inspect">View all history</a>
        </div>
        {(stats.recent_inspections ?? []).length === 0 ? (
          <Empty title="No inspections recorded yet">
            <p>Select a product with an active model in the Inspect page to run your first inspection.</p>
          </Empty>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Image</th>
                  <th>Product</th>
                  <th>Status</th>
                  <th>Predicted class</th>
                  <th className="right">Confidence</th>
                  <th>Model</th>
                  <th>Inspected at</th>
                </tr>
              </thead>
              <tbody>
                {stats.recent_inspections.map((item) => (
                  <tr key={item.id}>
                    <td>
                      <img
                        src={assetUrl(item.image_url)}
                        alt={`Inspection ${item.id}`}
                        style={{ width: 46, height: 36, objectFit: "cover", borderRadius: 6, border: "1px solid var(--line)" }}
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
                    <td className="muted" style={{ fontSize: "0.85rem" }}>
                      {item.model_name ? `${item.model_name} v${item.model_version}` : "–"}
                    </td>
                    <td className="muted" style={{ fontSize: "0.84rem" }}>{formatDate(item.inspected_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
