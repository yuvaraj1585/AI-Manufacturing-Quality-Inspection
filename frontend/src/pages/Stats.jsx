import { useState } from "react";
import { api, assetUrl } from "../api.js";
import { useLoad } from "../hooks.js";
import { formatBytes } from "../hooks.js";
import { CheckCircleIcon, ChartIcon, CpuIcon, HardDriveIcon, ImageIcon, ScanIcon } from "../components/Icons.jsx";
import {
  BarList,
  ConfusionMatrixTable,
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

function EvaluationCard({ evalItem }) {
  const val = evalItem.validation || {};
  const test = evalItem.test_evaluation;
  const perClassEntries = test?.per_class ? Object.entries(test.per_class) : [];

  return (
    <div className="report-card">
      <div className="report-head">
        <div className="actions">
          <b>{evalItem.name}</b>
          <span className="chip">v{evalItem.version}</span>
          {val.architecture && <code>{val.architecture}</code>}
          {evalItem.is_active && (
            <span className="chip ok">
              <CheckCircleIcon size={13} /> Active model
            </span>
          )}
          {evalItem.product_name && <span className="muted">Product: {evalItem.product_name}</span>}
        </div>
        <a className="btn small" href={`#/models?product=${evalItem.product_id}`}>Open in Models</a>
      </div>

      <div className="grid-2">
        <div className="panel" style={{ padding: 14 }}>
          <div className="panel-head" style={{ marginBottom: 10 }}>
            <h3>Validation metrics (during training)</h3>
            <span className="chip">Val split</span>
          </div>
          <div className="report-metrics">
            <div className="report-metric">
              <span>Validation accuracy</span>
              <b className="num">{val.val_accuracy != null ? `${(val.val_accuracy * 100).toFixed(1)}%` : "–"}</b>
            </div>
            <div className="report-metric">
              <span>Val loss</span>
              <b className="num">{val.val_loss != null ? val.val_loss.toFixed(4) : "–"}</b>
            </div>
            <div className="report-metric">
              <span>Train loss</span>
              <b className="num">{val.train_loss != null ? val.train_loss.toFixed(4) : "–"}</b>
            </div>
            <div className="report-metric">
              <span>Epochs</span>
              <b className="num">{val.epochs_completed ?? "–"}</b>
            </div>
          </div>
        </div>

        <div className="panel" style={{ padding: 14 }}>
          <div className="panel-head" style={{ marginBottom: 10 }}>
            <h3>Independent test metrics (held-out split)</h3>
            <span className="chip ok">Test split</span>
          </div>
          {!test ? (
            <p className="muted">
              No independent test evaluation file found for this model yet. Run test evaluation from the Models page.
            </p>
          ) : (
            <div className="report-metrics">
              <div className="report-metric">
                <span>Test accuracy</span>
                <b className="num">{test.test_accuracy != null ? `${(test.test_accuracy * 100).toFixed(2)}%` : "–"}</b>
              </div>
              <div className="report-metric">
                <span>Test images</span>
                <b className="num">{test.total_images_evaluated.toLocaleString()}</b>
              </div>
              <div className="report-metric">
                <span>Macro F1-score</span>
                <b className="num">{test.macro_f1 != null ? test.macro_f1.toFixed(4) : "–"}</b>
              </div>
              <div className="report-metric">
                <span>Macro precision / recall</span>
                <b className="num">
                  {test.macro_precision != null ? test.macro_precision.toFixed(3) : "–"} /{" "}
                  {test.macro_recall != null ? test.macro_recall.toFixed(3) : "–"}
                </b>
              </div>
            </div>
          )}
        </div>
      </div>

      {test && (
        <div className="grid-2">
          <div>
            <div className="muted" style={{ fontSize: "0.82rem", marginBottom: 6 }}>
              Per-class test precision, recall &amp; F1-score
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Class</th>
                    <th className="right">Precision</th>
                    <th className="right">Recall</th>
                    <th className="right">F1-score</th>
                    <th className="right">Support</th>
                  </tr>
                </thead>
                <tbody>
                  {perClassEntries.map(([cls, m]) => (
                    <tr key={cls}>
                      <td><b>{cls}</b></td>
                      <td className="right num">{m.precision != null ? m.precision.toFixed(4) : "–"}</td>
                      <td className="right num">{m.recall != null ? m.recall.toFixed(4) : "–"}</td>
                      <td className="right num">{m.f1_score != null ? m.f1_score.toFixed(4) : "–"}</td>
                      <td className="right num">{m.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <div className="muted" style={{ fontSize: "0.82rem", marginBottom: 6 }}>
              Independent test confusion matrix ({test.total_images_evaluated} images)
            </div>
            <ConfusionMatrixTable matrix={test.confusion_matrix} />
            {(test.false_positives != null || test.false_negatives != null) && (
              <div className="muted" style={{ fontSize: "0.82rem", marginTop: 8 }}>
                False positives (good → defective): <b className="num">{test.false_positives ?? 0}</b> · False negatives (defective → good):{" "}
                <b className="num">{test.false_negatives ?? 0}</b>
              </div>
            )}
          </div>
        </div>
      )}

      {evalItem.artifacts?.test_confusion_matrix && (
        <div className="actions">
          <a className="btn small" href={assetUrl(evalItem.artifacts.test_confusion_matrix)} target="_blank" rel="noreferrer">
            Open confusion matrix PNG
          </a>
          {evalItem.artifacts.misclassified_contact_sheet && (
            <a className="btn small" href={assetUrl(evalItem.artifacts.misclassified_contact_sheet)} target="_blank" rel="noreferrer">
              View misclassified contact sheet
            </a>
          )}
        </div>
      )}
    </div>
  );
}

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

  const classEntries = Object.entries(s?.class_distribution ?? {}).map(([label, value]) => ({
    label,
    value,
    color: label.toLowerCase() === "good" || label.toLowerCase() === "ok" ? "var(--ok)" : "var(--ng)",
  }));
  const insp = s?.inspection_summary ?? { total: 0, ok_count: 0, ng_count: 0 };

  return (
    <div className="stack">
      <PageHead title="Statistics & analytics">
        Dataset composition, split and class distributions, label completion, model validation vs. independent test evaluation metrics, and inspection trends.
      </PageHead>

      <section className="panel" style={{ padding: "14px 18px" }}>
        <div className="filters" style={{ marginBottom: 0 }}>
          <select aria-label="Product" value={productId} onChange={(e) => { setProductId(e.target.value); setDatasetId(""); }}>
            <option value="">All products</option>
            {products.data?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <select aria-label="Dataset" value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
            <option value="">All datasets</option>
            {options.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
        </div>
      </section>

      <ErrorNote error={error} onRetry={reload} />
      {loading && !s && <LoadingBlock text="Calculating statistics…" />}
      {s && s.total_images === 0 && (
        <section className="panel"><Empty title="No images in this selection">Upload or register a dataset to see dataset statistics.</Empty></section>
      )}
      {s && s.total_images > 0 && (
        <>
          <div className="figures">
            <StatCard
              label="Total images"
              value={s.total_images.toLocaleString()}
              icon={ImageIcon}
              sub={`${(s.filesystem_images ?? 0).toLocaleString()} filesystem · ${(s.uploaded_images ?? 0).toLocaleString()} uploaded`}
            />
            <StatCard label="Total size" value={formatBytes(s.total_size_bytes)} icon={HardDriveIcon} />
            <StatCard label="Width range (px)" value={`${s.dimensions.min_width}–${s.dimensions.max_width}`} icon={ChartIcon} />
            <StatCard label="Height range (px)" value={`${s.dimensions.min_height}–${s.dimensions.max_height}`} icon={ChartIcon} />
          </div>

          <div className="grid-2">
            <section className="panel stack">
              <div className="panel-head">
                <h2>Dataset split distribution</h2>
              </div>
              <SplitStrip splits={s.split_distribution} />
              <div style={{ paddingTop: 10, borderTop: "1px solid var(--line)" }}>
                <div className="muted" style={{ fontSize: "0.82rem", marginBottom: 6 }}>Label completion</div>
                <LabelStrip counts={s.label_status_distribution} />
              </div>
            </section>

            <section className="panel stack">
              <div className="panel-head">
                <h2>Class distribution</h2>
              </div>
              {classEntries.length > 0 ? (
                <>
                  <RatioBar items={classEntries} />
                  <BarList rows={classEntries} />
                </>
              ) : (
                <p className="muted">No class labels recorded yet in this selection.</p>
              )}
            </section>
          </div>

          <div className="grid-2">
            <section className="panel">
              <div className="panel-head">
                <h2>Image formats</h2>
              </div>
              <BarList rows={Object.entries(s.format_distribution).map(([label, value]) => ({ label, value }))} />
            </section>
            <section className="panel">
              <div className="panel-head">
                <h2>Most common resolutions</h2>
              </div>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Width × height</th><th className="right">Images</th></tr></thead>
                  <tbody>
                    {s.dimensions.common_resolutions.map((r) => (
                      <tr key={`${r.width}x${r.height}`}><td className="num">{r.width} × {r.height}</td><td className="right num">{r.count.toLocaleString()}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="muted" style={{ marginTop: 10, fontSize: "0.85rem" }}>
                Average {s.dimensions.avg_width} × {s.dimensions.avg_height} px
              </p>
            </section>
          </div>

          <div className="grid-2">
            <section className="panel">
              <div className="panel-head">
                <h2>Images per product</h2>
              </div>
              <BarList rows={s.images_per_product.map((p) => ({ label: p.product_name, value: p.image_count }))} />
            </section>
            <section className="panel">
              <div className="panel-head">
                <h2>Images per dataset</h2>
              </div>
              {s.images_per_dataset.length === 0 ? <p className="muted">No datasets.</p> : (
                <BarList rows={s.images_per_dataset.map((d) => ({ label: d.dataset_name, value: d.image_count }))} />
              )}
            </section>
          </div>
        </>
      )}

      {s && (
        <>
          <section className="panel stack">
            <div className="panel-head">
              <div>
                <h2>Model evaluation metrics (validation vs. independent test)</h2>
                <span className="muted" style={{ fontSize: "0.85rem" }}>
                  Loaded directly from registered models&apos; training results and evaluation reports on disk
                </span>
              </div>
            </div>
            {(s.model_evaluations ?? []).length === 0 ? (
              <Empty title="No registered models">
                <p>Train or register a model in the Models page to view validation and test evaluation metrics.</p>
              </Empty>
            ) : (
              <div className="stack">
                {s.model_evaluations.map((ev) => (
                  <EvaluationCard key={ev.model_id} evalItem={ev} />
                ))}
              </div>
            )}
          </section>

          <section className="panel stack">
            <div className="panel-head">
              <div>
                <h2>Inspection trends &amp; GOOD vs. DEFECTIVE results</h2>
                <span className="muted" style={{ fontSize: "0.85rem" }}>
                  Live quality inspection outcomes across {insp.total.toLocaleString()} recorded inspection(s)
                </span>
              </div>
              <a className="btn small" href="#/inspect"><ScanIcon size={13} /> Open Inspect</a>
            </div>
            {insp.total === 0 ? (
              <Empty title="No inspections recorded yet">
                <p>Run inspections in the Inspect page to populate GOOD vs DEFECTIVE trends.</p>
              </Empty>
            ) : (
              <>
                <RatioBar
                  items={[
                    { label: "GOOD (OK)", value: insp.ok_count, color: "var(--ok)" },
                    { label: "DEFECTIVE (NG)", value: insp.ng_count, color: "var(--ng)" },
                  ]}
                />
                {(s.inspection_trends ?? []).length > 0 && (
                  <LineChart
                    data={s.inspection_trends}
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
                )}
              </>
            )}
          </section>
        </>
      )}
    </div>
  );
}
