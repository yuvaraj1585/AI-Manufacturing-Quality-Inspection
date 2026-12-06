import { useEffect, useRef, useState } from "react";
import { api, assetUrl } from "../api.js";
import { formatDate, navigate, useLoad, useNotice } from "../hooks.js";
import {
  formatAccuracy,
  formatDuration,
  formatJobStage,
  formatLoss,
  formatPct,
  formatTop5,
  resolveJobLiveMetrics,
  resolveJobProgress,
  validateTrainingForm,
} from "../utils.js";
import { AlertIcon, ChartIcon, CheckCircleIcon, CloseIcon, CpuIcon, PlusIcon, ScanIcon } from "../components/Icons.jsx";
import {
  ConfirmModal,
  ConfusionMatrixTable,
  Empty,
  ErrorNote,
  LineChart,
  LoadingBlock,
  Modal,
  PageHead,
} from "../components/ui.jsx";

const MODEL_ARCHITECTURES = [
  { value: "yolov8n-cls", label: "YOLOv8n-cls (Nano — fastest)" },
  { value: "yolov8s-cls", label: "YOLOv8s-cls (Small)" },
  { value: "yolov8m-cls", label: "YOLOv8m-cls (Medium)" },
  { value: "yolov8l-cls", label: "YOLOv8l-cls (Large)" },
  { value: "yolov8x-cls", label: "YOLOv8x-cls (Extra Large)" },
  { value: "yolo26n-cls", label: "YOLO26n-cls (Nano)" },
];

const DEVICE_OPTIONS = [
  { value: "", label: "Auto (CUDA GPU if available, else CPU)" },
  { value: "cpu", label: "CPU" },
  { value: "0", label: "CUDA GPU 0" },
];

const FS_DATASET_VALUE = "__filesystem__";

function ModelEvaluationModal({ model, onClose, onEvaluated }) {
  const notify = useNotice();
  const [evalData, setEvalData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState(null);

  const load = () => {
    setLoading(true);
    setError(null);
    api.modelEvaluation(model.id)
      .then(setEvalData)
      .catch(setError)
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, [model.id]);

  const runTestEval = async () => {
    setRunning(true);
    try {
      const updated = await api.evaluateModel(model.id);
      setEvalData(updated);
      notify("Independent test evaluation completed");
      onEvaluated?.();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setRunning(false);
    }
  };

  const val = evalData?.validation || {};
  const test = evalData?.test_evaluation;
  const curves = evalData?.training_curves || [];
  const perClass = test?.per_class ? Object.entries(test.per_class) : [];

  return (
    <Modal label={`Evaluation report: ${model.name} v${model.version}`} onClose={onClose}>
      <div className="annotation-modal-head">
        <div>
          <h2>{model.name} (v{model.version}) — Evaluation report</h2>
          <p className="muted">
            {val.architecture ? `${val.architecture} · ` : ""}
            {model.is_active ? "Currently active inspection model" : "Inactive registered model"}
          </p>
        </div>
        <div className="actions">
          <button type="button" className="btn small" disabled={running || !model.file_exists} onClick={runTestEval}>
            <ChartIcon size={14} /> {running ? "Evaluating…" : test ? "Re-run test eval" : "Run test evaluation"}
          </button>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close">
            <CloseIcon size={16} />
          </button>
        </div>
      </div>

      {loading && <LoadingBlock text="Loading training curves and evaluation metrics…" />}
      {error && <ErrorNote error={error} onRetry={load} />}

      {evalData && (
        <div className="stack">
          <div className="grid-2">
            <div className="report-card">
              <div className="report-head">
                <b>Validation metrics</b>
                <span className="chip">Val split</span>
              </div>
              <div className="report-metrics">
                <div className="report-metric">
                  <span>Val accuracy</span>
                  <b className="num">{val.val_accuracy != null ? `${(val.val_accuracy * 100).toFixed(2)}%` : "–"}</b>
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

            <div className="report-card">
              <div className="report-head">
                <b>Independent test metrics</b>
                <span className="chip ok">Test split</span>
              </div>
              {!test ? (
                <p className="muted">
                  No independent test evaluation saved for this model yet. Click &ldquo;Run test evaluation&rdquo; above if a test split is configured.
                </p>
              ) : (
                <div className="report-metrics">
                  <div className="report-metric">
                    <span>Test accuracy</span>
                    <b className="num">{test.test_accuracy != null ? `${(test.test_accuracy * 100).toFixed(2)}%` : "–"}</b>
                  </div>
                  <div className="report-metric">
                    <span>Test images</span>
                    <b className="num">{test.total_images_evaluated}</b>
                  </div>
                  <div className="report-metric">
                    <span>Macro F1</span>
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

          {curves.length > 0 && (
            <div className="grid-2">
              <div className="panel" style={{ padding: 14 }}>
                <div className="panel-head"><h3>Loss curve ({curves.length} epochs)</h3></div>
                <LineChart
                  data={curves}
                  xKey="epoch"
                  xLabel="Epoch"
                  yFormat={(v) => v.toFixed(2)}
                  series={[
                    { key: "train_loss", label: "Train loss", color: "var(--gauge)" },
                    { key: "val_loss", label: "Val loss", color: "var(--review)" },
                  ]}
                />
              </div>
              <div className="panel" style={{ padding: 14 }}>
                <div className="panel-head"><h3>Validation accuracy curve</h3></div>
                <LineChart
                  data={curves.map((c) => ({
                    ...c,
                    acc_pct: c.accuracy_top1 != null ? c.accuracy_top1 * 100 : null,
                  }))}
                  xKey="epoch"
                  xLabel="Epoch"
                  yFormat={(v) => `${v.toFixed(0)}%`}
                  series={[{ key: "acc_pct", label: "Val Top-1 Acc (%)", color: "var(--ok)" }]}
                />
              </div>
            </div>
          )}

          {test && (
            <div className="grid-2">
              <div>
                <div className="muted" style={{ fontSize: "0.82rem", marginBottom: 6 }}>Per-class test report</div>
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
                      {perClass.map(([cls, m]) => (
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
                <div className="muted" style={{ fontSize: "0.82rem", marginBottom: 6 }}>Confusion matrix</div>
                <ConfusionMatrixTable matrix={test.confusion_matrix} />
                {(test.false_positive_files?.length > 0 || test.false_negative_files?.length > 0) && (
                  <div className="note warn" style={{ marginTop: 10 }}>
                    {test.false_negative_files?.length > 0 && (
                      <div><b>False negatives ({test.false_negative_files.length}):</b> {test.false_negative_files.join(", ")}</div>
                    )}
                    {test.false_positive_files?.length > 0 && (
                      <div><b>False positives ({test.false_positive_files.length}):</b> {test.false_positive_files.join(", ")}</div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {Object.keys(evalData.artifacts || {}).length > 0 && (
            <div className="report-card">
              <b>Saved visual artifacts</b>
              <div className="actions">
                {evalData.artifacts.test_confusion_matrix && (
                  <a className="btn small" href={assetUrl(evalData.artifacts.test_confusion_matrix)} target="_blank" rel="noreferrer">
                    Test confusion matrix PNG
                  </a>
                )}
                {evalData.artifacts.misclassified_contact_sheet && (
                  <a className="btn small" href={assetUrl(evalData.artifacts.misclassified_contact_sheet)} target="_blank" rel="noreferrer">
                    Misclassified contact sheet PNG
                  </a>
                )}
                {evalData.artifacts.training_results_plot && (
                  <a className="btn small" href={assetUrl(evalData.artifacts.training_results_plot)} target="_blank" rel="noreferrer">
                    Ultralytics results.png
                  </a>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </Modal>
  );
}

export default function Models({ params }) {
  const notify = useNotice();
  const products = useLoad(() => api.products(), []);
  const [productId, setProductId] = useState(params.product ?? "");
  const [models, setModels] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [datasets, setDatasets] = useState([]);
  const [fsCheck, setFsCheck] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [activatingId, setActivatingId] = useState(null);
  const [confirmAction, setConfirmAction] = useState(null);
  const [evalModel, setEvalModel] = useState(null);

  // Training form & validation state
  const [selectedDataset, setSelectedDataset] = useState("");
  const [labelMode, setLabelMode] = useState("auto");
  const [dsValidation, setDsValidation] = useState(null);
  const [dsValidating, setDsValidating] = useState(false);
  const [dsValError, setDsValError] = useState(null);

  const [trainForm, setTrainForm] = useState({
    model_name: "yolov8n-cls",
    image_size: 224,
    batch_size: 16,
    epochs: 50,
    patience: 10,
    device: "",
  });
  const [trainBusy, setTrainBusy] = useState(false);
  const [trainError, setTrainError] = useState(null);
  const trainInFlightRef = useRef(false);

  // Selected job detail, curves & polling
  const [selectedJobId, setSelectedJobId] = useState(null);
  const [selectedJobDetail, setSelectedJobDetail] = useState(null);
  const [jobCurves, setJobCurves] = useState([]);
  const selectedJobIdRef = useRef(null);
  const prevActiveIdsRef = useRef(new Set());

  useEffect(() => {
    selectedJobIdRef.current = selectedJobId;
  }, [selectedJobId]);

  // Manual register modal
  const [showRegister, setShowRegister] = useState(false);
  const [regForm, setRegForm] = useState({ name: "", version: "1", file_path: "" });
  const [regBusy, setRegBusy] = useState(false);
  const [regError, setRegError] = useState(null);

  useEffect(() => {
    if (!productId && products.data?.length) {
      setProductId(String(products.data[0].id));
    }
  }, [productId, products.data]);

  const loadForProduct = async (pid) => {
    if (!pid) {
      setModels([]);
      setJobs([]);
      setDatasets([]);
      setFsCheck(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [modelRows, jobRows, dsRows, fsValidation] = await Promise.all([
        api.models(pid),
        api.trainingJobs(pid),
        api.datasets(pid),
        api.validateTrainingDataset({ product_id: pid }).catch(() => null),
      ]);
      const realDatasets = dsRows.filter((d) => !d.name.startsWith("__training__"));
      const hasFsRecord = realDatasets.some((d) => d.source_type === "filesystem");
      setModels(modelRows);
      setJobs(jobRows);
      setDatasets(realDatasets);
      setFsCheck(hasFsRecord ? null : fsValidation);

      setSelectedDataset((prev) => {
        if (prev && realDatasets.some((d) => String(d.id) === String(prev))) return prev;
        if (prev === FS_DATASET_VALUE && !hasFsRecord && fsValidation?.valid) return prev;
        const fsDs = realDatasets.find((d) => d.source_type === "filesystem");
        if (fsDs) return String(fsDs.id);
        if (realDatasets.length > 0) return String(realDatasets[0].id);
        if (fsValidation?.valid) return FS_DATASET_VALUE;
        return "";
      });

      setSelectedJobId((prev) => {
        if (prev && jobRows.some((j) => j.id === prev)) return prev;
        const active = jobRows.find((j) => {
          const st = j.live_status || j.status;
          return st === "running" || st === "pending";
        });
        return active?.id ?? jobRows[0]?.id ?? null;
      });
    } catch (err) {
      setError(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    setModels([]);
    setJobs([]);
    setDatasets([]);
    setFsCheck(null);
    setSelectedDataset("");
    setDsValidation(null);
    setDsValError(null);
    setTrainError(null);
    setSelectedJobId(null);
    setSelectedJobDetail(null);
    setJobCurves([]);
    prevActiveIdsRef.current = new Set();
    loadForProduct(productId);
  }, [productId]);

  const runDatasetValidation = async (pid, dsChoice, mode) => {
    if (!pid || !dsChoice) {
      setDsValidation(null);
      setDsValError(null);
      return;
    }
    setDsValidating(true);
    setDsValError(null);
    try {
      const query = dsChoice === FS_DATASET_VALUE
        ? { product_id: pid }
        : { product_id: pid, dataset_id: dsChoice, label_mode: mode };
      const res = await api.validateTrainingDataset(query);
      setDsValidation(res);
    } catch (err) {
      setDsValidation(null);
      setDsValError(err);
    } finally {
      setDsValidating(false);
    }
  };

  useEffect(() => {
    runDatasetValidation(productId, selectedDataset, labelMode);
  }, [productId, selectedDataset, labelMode]);

  useEffect(() => {
    let cancelled = false;
    if (!selectedJobId) {
      setSelectedJobDetail(null);
      setJobCurves([]);
      return;
    }
    Promise.all([
      api.trainingJob(selectedJobId),
      api.trainingCurves(selectedJobId).catch(() => ({ points: [] })),
    ])
      .then(([detail, curves]) => {
        if (!cancelled) {
          setSelectedJobDetail(detail);
          setJobCurves(curves?.points || []);
        }
      })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [selectedJobId]);

  const hasActiveJob = jobs.some((j) => {
    const st = j.live_status || j.status;
    return st === "pending" || st === "running";
  });

  useEffect(() => {
    if (!productId) return;
    const currentActiveIds = new Set(
      jobs
        .filter((j) => {
          const st = j.live_status || j.status;
          return st === "pending" || st === "running";
        })
        .map((j) => j.id)
    );

    for (const prevId of prevActiveIdsRef.current) {
      if (!currentActiveIds.has(prevId)) {
        const finished = jobs.find(
          (j) => j.id === prevId && String(j.product_id) === String(productId)
        );
        if (finished) {
          const stage = formatJobStage(finished);
          if (finished.status === "completed") {
            notify(`Training job #${prevId} completed and registered a new model`);
          } else {
            notify(`Training job #${prevId} ${stage.label.toLowerCase()}: ${finished.error_message || "see logs"}`, "error");
          }
          api.models(productId).then(setModels).catch(() => {});
          if (selectedJobIdRef.current === prevId) {
            api.trainingJob(prevId).then(setSelectedJobDetail).catch(() => {});
            api.trainingCurves(prevId).then((c) => setJobCurves(c?.points || [])).catch(() => {});
          }
        }
      }
    }
    prevActiveIdsRef.current = currentActiveIds;
  }, [jobs, productId, notify]);

  useEffect(() => {
    if (!productId || !hasActiveJob) return;

    const timer = setInterval(async () => {
      try {
        const activeDetailId = selectedJobIdRef.current;
        const [jobRows, detail, curves] = await Promise.all([
          api.trainingJobs(productId),
          activeDetailId ? api.trainingJob(activeDetailId) : Promise.resolve(null),
          activeDetailId ? api.trainingCurves(activeDetailId).catch(() => null) : Promise.resolve(null),
        ]);
        setJobs(jobRows);
        if (detail) setSelectedJobDetail(detail);
        if (curves?.points) setJobCurves(curves.points);
      } catch {
        // Ignore transient poll errors; next tick will retry
      }
    }, 2000);

    return () => clearInterval(timer);
  }, [productId, hasActiveJob]);

  const activeModel = models.find((m) => m.is_active);
  const selectedProduct = products.data?.find((p) => String(p.id) === String(productId));
  const selectedDsObj = datasets.find((d) => String(d.id) === String(selectedDataset));
  const activeTrainingJob = jobs.find((j) => {
    const st = j.live_status || j.status;
    return st === "pending" || st === "running";
  });

  const handleStartTraining = async (e) => {
    e.preventDefault();
    if (!productId || !selectedDataset || trainInFlightRef.current || trainBusy) return;
    setTrainError(null);

    const validationErr = validateTrainingForm(trainForm);
    if (validationErr) {
      setTrainError(new Error(validationErr));
      return;
    }

    trainInFlightRef.current = true;
    setTrainBusy(true);
    try {
      const payload = {
        product_id: Number(productId),
        model_name: trainForm.model_name,
        image_size: Number(trainForm.image_size),
        batch_size: Number(trainForm.batch_size),
        epochs: Number(trainForm.epochs),
        patience: Number(trainForm.patience),
        device: trainForm.device,
      };
      if (selectedDataset !== FS_DATASET_VALUE) {
        payload.dataset_id = Number(selectedDataset);
        if (selectedDsObj?.source_type !== "filesystem") {
          payload.label_mode = labelMode;
        }
      }

      const job = await api.startTraining(payload);
      notify(`Training job #${job.id} started (${job.architecture})`);
      setSelectedJobId(job.id);
      setSelectedJobDetail(job);
      await loadForProduct(productId);
    } catch (err) {
      setTrainError(err);
    } finally {
      trainInFlightRef.current = false;
      setTrainBusy(false);
    }
  };

  const executeModelSwitch = async () => {
    if (!confirmAction) return;
    const { type, model } = confirmAction;
    setActivatingId(model.id);
    try {
      if (type === "activate") {
        const activated = await api.activateModel(model.id, productId);
        notify(`Activated ${activated.name} v${activated.version}`);
      } else {
        const deactivated = await api.deactivateModel(model.id, productId);
        notify(`Deactivated ${deactivated.name} v${deactivated.version}`);
      }
      setConfirmAction(null);
      await loadForProduct(productId);
    } catch (err) {
      notify(err.message || "Could not update model status", "error");
      setConfirmAction(null);
    } finally {
      setActivatingId(null);
    }
  };

  const handleActivate = (model) => {
    if (activeModel && activeModel.id !== model.id) {
      setConfirmAction({
        type: "activate",
        model,
        title: "Switch / rollback active model",
        message: `Activate ${model.name} (v${model.version}) and replace ${activeModel.name} (v${activeModel.version}) for live inspections of ${selectedProduct?.name}?`,
        confirmLabel: "Activate model",
        tone: "primary",
      });
      return;
    }
    setActivatingId(model.id);
    api.activateModel(model.id, productId)
      .then((activated) => {
        notify(`Activated ${activated.name} v${activated.version}`);
        return loadForProduct(productId);
      })
      .catch((err) => notify(err.message || "Could not activate model", "error"))
      .finally(() => setActivatingId(null));
  };

  const handleDeactivate = (model) => {
    setConfirmAction({
      type: "deactivate",
      model,
      title: "Deactivate model",
      message: `Deactivate ${model.name} (v${model.version})? Inspections for ${selectedProduct?.name} will require activating a model before running.`,
      confirmLabel: "Deactivate",
      tone: "danger",
    });
  };

  const handleRetryFailedJob = (job) => {
    let parsed = {};
    try {
      parsed = job.parameters_json ? JSON.parse(job.parameters_json) : {};
    } catch {
      parsed = {};
    }
    setTrainForm((prev) => ({
      ...prev,
      model_name: job.architecture || prev.model_name,
      image_size: parsed.image_size ?? prev.image_size,
      batch_size: parsed.batch_size ?? prev.batch_size,
      epochs: parsed.epochs ?? prev.epochs,
      patience: parsed.patience ?? prev.patience,
      device: parsed.device ?? prev.device,
    }));
    if (job.dataset_id && datasets.some((d) => d.id === job.dataset_id)) {
      setSelectedDataset(String(job.dataset_id));
    }
    notify(`Loaded configuration from Job #${job.id} into the training form above`);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const handleRegister = async (e) => {
    e.preventDefault();
    setRegBusy(true);
    setRegError(null);
    try {
      const created = await api.registerModel({
        product_id: Number(productId),
        name: regForm.name,
        version: regForm.version || null,
        file_path: regForm.file_path,
      });
      notify(`Registered ${created.name} v${created.version}`);
      setShowRegister(false);
      setRegForm({ name: "", version: "1", file_path: "" });
      await loadForProduct(productId);
    } catch (err) {
      setRegError(err);
    } finally {
      setRegBusy(false);
    }
  };

  const detailStage = formatJobStage(selectedJobDetail);
  const detailStatus = selectedJobDetail?.live_status || selectedJobDetail?.status;
  const detailProgress = resolveJobProgress(selectedJobDetail);
  const detailMetrics = resolveJobLiveMetrics(selectedJobDetail);
  const detailLatestStage = selectedJobDetail?.progress_messages?.length
    ? selectedJobDetail.progress_messages[selectedJobDetail.progress_messages.length - 1]
    : null;

  return (
    <div className="stack">
      <PageHead
        title="Models & training"
        actions={
          <div className="actions">
            {activeModel && (
              <button className="btn" onClick={() => navigate("inspect", { product: productId })}>
                <ScanIcon size={15} /> Inspect image
              </button>
            )}
            <button
              className="btn"
              disabled={!productId}
              onClick={() => {
                const slug = selectedProduct?.slug || "model";
                setRegForm({ name: `${slug}-yolov8n-cls`, version: "1", file_path: "" });
                setRegError(null);
                setShowRegister(true);
              }}
            >
              <PlusIcon size={15} /> Register existing .pt
            </button>
          </div>
        }
      >
        Validate datasets, train YOLO classification models per product, visualize epoch loss and accuracy curves, compare models, and manage activation or rollback.
      </PageHead>

      <section className="panel">
        <div className="form-row">
          <label className="field">
            Product
            <select value={productId} onChange={(e) => setProductId(e.target.value)}>
              <option value="">Select a product</option>
              {products.data?.map((p) => (
                <option key={p.id} value={p.id}>{p.name}</option>
              ))}
            </select>
          </label>
          <div className="field">
            <span>Active inspection model</span>
            <div>
              {activeModel ? (
                <span className="chip ok">
                  <CheckCircleIcon size={14} /> {activeModel.name} v{activeModel.version}
                  {activeModel.val_accuracy != null && ` · Val ${(activeModel.val_accuracy * 100).toFixed(1)}%`}
                  {activeModel.test_accuracy != null && ` · Test ${(activeModel.test_accuracy * 100).toFixed(2)}%`}
                </span>
              ) : (
                <span className="chip warn">No active model</span>
              )}
            </div>
          </div>
        </div>
      </section>

      {error && <ErrorNote error={error} onRetry={() => loadForProduct(productId)} />}

      {productId && (
        <section className="panel stack">
          <div className="panel-head">
            <div>
              <h2>Train classification model</h2>
              <span className="muted" style={{ fontSize: "0.85rem" }}>
                Prepares a leakage-safe train/val/test split or uses a registered filesystem dataset without modifying original images
              </span>
            </div>
            {selectedDataset && (
              <button
                type="button"
                className="btn small"
                disabled={dsValidating}
                onClick={() => runDatasetValidation(productId, selectedDataset, labelMode)}
              >
                {dsValidating ? "Checking…" : "Re-check dataset"}
              </button>
            )}
          </div>

          <form className="stack" onSubmit={handleStartTraining}>
            <div className="form-row">
              <label className="field">
                Dataset
                <select
                  value={selectedDataset}
                  disabled={trainBusy}
                  onChange={(e) => { setSelectedDataset(e.target.value); setTrainError(null); }}
                >
                  <option value="">Select a dataset</option>
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.image_count.toLocaleString()} image{d.image_count === 1 ? "" : "s"} · {d.source_type === "filesystem" ? "Filesystem" : "Uploaded"})
                    </option>
                  ))}
                  {fsCheck?.valid && (
                    <option value={FS_DATASET_VALUE}>
                      Prepared directory: dataset/{selectedProduct?.slug}
                    </option>
                  )}
                </select>
              </label>

              {selectedDataset && selectedDataset !== FS_DATASET_VALUE && selectedDsObj?.source_type !== "filesystem" && (
                <label className="field">
                  Class mapping
                  <select
                    value={labelMode}
                    disabled={trainBusy}
                    onChange={(e) => setLabelMode(e.target.value)}
                  >
                    <option value="auto">Auto (defect categories if single-label, else binary)</option>
                    <option value="binary">Binary (good vs defective)</option>
                    <option value="category">By defect category (good + each defect)</option>
                  </select>
                </label>
              )}

              <label className="field">
                Model architecture
                <select
                  value={trainForm.model_name}
                  disabled={trainBusy}
                  onChange={(e) => setTrainForm((f) => ({ ...f, model_name: e.target.value }))}
                >
                  {MODEL_ARCHITECTURES.map((m) => (
                    <option key={m.value} value={m.value}>{m.label}</option>
                  ))}
                </select>
              </label>

              <label className="field">
                Device
                <select
                  value={trainForm.device}
                  disabled={trainBusy}
                  onChange={(e) => setTrainForm((f) => ({ ...f, device: e.target.value }))}
                >
                  {DEVICE_OPTIONS.map((d) => (
                    <option key={d.value} value={d.value}>{d.label}</option>
                  ))}
                </select>
              </label>
            </div>

            <div className="form-row">
              <label className="field">
                Image size (px)
                <input type="number" min={32} max={1280} step={32} required disabled={trainBusy} value={trainForm.image_size} onChange={(e) => setTrainForm((f) => ({ ...f, image_size: e.target.value }))} />
              </label>
              <label className="field">
                Batch size
                <input type="number" min={1} max={256} required disabled={trainBusy} value={trainForm.batch_size} onChange={(e) => setTrainForm((f) => ({ ...f, batch_size: e.target.value }))} />
              </label>
              <label className="field">
                Epochs
                <input type="number" min={1} max={1000} required disabled={trainBusy} value={trainForm.epochs} onChange={(e) => setTrainForm((f) => ({ ...f, epochs: e.target.value }))} />
              </label>
              <label className="field">
                Early stopping patience
                <input type="number" min={0} max={200} required disabled={trainBusy} value={trainForm.patience} onChange={(e) => setTrainForm((f) => ({ ...f, patience: e.target.value }))} />
              </label>
            </div>

            {!selectedDataset && datasets.length === 0 && !fsCheck?.valid && (
              <div className="note warn">
                No datasets exist for this product yet.{" "}
                <button type="button" className="btn small" onClick={() => navigate("datasets")}>
                  Create a dataset
                </button>{" "}
                and upload labelled images before training.
              </div>
            )}

            {dsValError && <ErrorNote error={dsValError} />}

            {dsValidation && (
              <div className="report-card">
                <div className="report-head">
                  <div className="actions">
                    <b>Dataset compatibility</b>
                    <span className={`chip ${dsValidation.valid ? "ok" : "ng"}`}>
                      {dsValidation.valid ? <CheckCircleIcon size={13} /> : <AlertIcon size={13} />}
                      {dsValidation.valid ? "READY FOR TRAINING" : "NOT COMPATIBLE"}
                    </span>
                    {dsValidation.resolved_label_mode && (
                      <span className="chip">Mode: {dsValidation.resolved_label_mode}</span>
                    )}
                  </div>
                  {dsValidation.class_names?.length > 0 && (
                    <span className="muted" style={{ fontSize: "0.84rem" }}>
                      Classes: <b>{dsValidation.class_names.join(", ")}</b>
                    </span>
                  )}
                </div>

                {dsValidation.class_names?.length > 0 && dsValidation.split_counts && (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Class</th>
                          <th className="right">Train</th>
                          <th className="right">Val</th>
                          <th className="right">Test</th>
                        </tr>
                      </thead>
                      <tbody>
                        {dsValidation.class_names.map((cls) => (
                          <tr key={cls}>
                            <td><b>{cls}</b></td>
                            <td className="right num">{dsValidation.split_counts.train?.[cls] ?? 0}</td>
                            <td className="right num">{dsValidation.split_counts.val?.[cls] ?? 0}</td>
                            <td className="right num">{dsValidation.split_counts.test?.[cls] ?? 0}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {dsValidation.errors?.length > 0 && (
                  <div className="note error">
                    <b>Why this dataset cannot be trained yet:</b>
                    <ul className="issue-list">
                      {dsValidation.errors.map((errMsg, idx) => <li key={idx}>{errMsg}</li>)}
                    </ul>
                  </div>
                )}
                {dsValidation.warnings?.length > 0 && (
                  <div className="note warn">
                    <ul className="issue-list">
                      {dsValidation.warnings.map((w, idx) => <li key={idx}>{w}</li>)}
                    </ul>
                  </div>
                )}
              </div>
            )}

            {activeTrainingJob && (
              <div className="note warn">
                Training job <b>#{activeTrainingJob.id}</b> is currently{" "}
                <b>{formatJobStage(activeTrainingJob).label}</b> for this product.
                Wait for it to finish before starting another run.
              </div>
            )}

            {trainError && <ErrorNote error={trainError} />}

            <div className="actions">
              <button
                type="submit"
                className="btn primary"
                disabled={
                  !selectedDataset ||
                  dsValidating ||
                  !dsValidation?.valid ||
                  Boolean(activeTrainingJob) ||
                  trainBusy
                }
              >
                <CpuIcon size={15} /> {trainBusy ? "Starting training…" : "Train model"}
              </button>
            </div>
          </form>
        </section>
      )}

      <section className="panel stack">
        <div className="panel-head">
          <div>
            <h2>Training jobs &amp; progress</h2>
            <span className="muted" style={{ fontSize: "0.85rem" }}>
              Live epoch progress, loss &amp; accuracy charts, stage logs, and validation metrics persisted across restarts
            </span>
          </div>
        </div>

        {jobs.length === 0 ? (
          <p className="muted">No training jobs recorded for this product yet.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Job</th>
                  <th>Dataset</th>
                  <th>Architecture</th>
                  <th>Status</th>
                  <th>Progress</th>
                  <th>Val Acc</th>
                  <th>Duration</th>
                  <th>Started</th>
                  <th className="right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => {
                  const stage = formatJobStage(job);
                  const prog = resolveJobProgress(job);
                  const liveMetrics = resolveJobLiveMetrics(job);
                  const matchingModel = job.model_id ? models.find((m) => m.id === job.model_id) : null;
                  return (
                    <tr
                      key={job.id}
                      style={selectedJobId === job.id ? { background: "var(--gauge-soft)" } : undefined}
                    >
                      <td className="num"><b>#{job.id}</b></td>
                      <td>{job.dataset_name || "–"}</td>
                      <td><code>{job.architecture || "–"}</code></td>
                      <td><span className={`chip ${stage.chip}`}>{stage.label}</span></td>
                      <td className="num">
                        {prog ? `${prog.current}/${prog.total} (${prog.pct}%)` : "–"}
                      </td>
                      <td className="num">{formatAccuracy(liveMetrics)}</td>
                      <td className="num muted">{formatDuration(job.duration_seconds)}</td>
                      <td className="muted" style={{ fontSize: "0.84rem" }}>{formatDate(job.started_at)}</td>
                      <td className="right">
                        <div className="actions" style={{ justifyContent: "flex-end" }}>
                          <button className="btn small" onClick={() => setSelectedJobId(job.id)}>
                            {selectedJobId === job.id ? "Viewing" : "Details"}
                          </button>
                          {job.status === "failed" && (
                            <button className="btn small" onClick={() => handleRetryFailedJob(job)}>
                              Load config
                            </button>
                          )}
                          {job.status === "completed" && matchingModel && !matchingModel.is_active && (
                            <button
                              className="btn small primary"
                              disabled={!matchingModel.file_exists || activatingId === matchingModel.id}
                              onClick={() => handleActivate(matchingModel)}
                            >
                              {activatingId === matchingModel.id ? "Activating…" : "Activate"}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {selectedJobDetail && (
          <div className="report-card">
            <div className="report-head">
              <div className="actions">
                <b>Job #{selectedJobDetail.id}</b>
                <span className={`chip ${detailStage.chip}`}>{detailStage.label}</span>
                <code>{selectedJobDetail.architecture || "–"}</code>
                {selectedJobDetail.device && (
                  <span className="chip">Device: {selectedJobDetail.device}</span>
                )}
                {selectedJobDetail.dataset_name && (
                  <span className="muted" style={{ fontSize: "0.84rem" }}>
                    Dataset: <b>{selectedJobDetail.dataset_name}</b>
                  </span>
                )}
              </div>
              <span className="muted num" style={{ fontSize: "0.84rem" }}>
                Duration: {formatDuration(selectedJobDetail.duration_seconds)}
              </span>
            </div>

            {(detailStatus === "running" || detailStatus === "pending") && (
              <div className="stack" style={{ gap: 8 }}>
                {detailProgress && detailProgress.total > 0 ? (
                  <>
                    <div className="panel-head" style={{ marginBottom: 0 }}>
                      <span style={{ fontSize: "0.86rem" }}>
                        Stage: <b>{detailStage.label}</b> ·{" "}
                        <b className="num">Epoch {detailProgress.current} / {detailProgress.total}</b>
                      </span>
                      <span className="num muted" style={{ fontSize: "0.84rem" }}>
                        {detailProgress.pct}%
                      </span>
                    </div>
                    <div className="bar">
                      <div style={{ width: `${detailProgress.pct}%` }} />
                    </div>
                  </>
                ) : (
                  <div className="note">
                    Stage: <b>{detailStage.label}</b> — {detailLatestStage || "Preparing…"}
                  </div>
                )}
              </div>
            )}

            {selectedJobDetail.error_message && (
              <div className="note error" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
                <span>
                  <b>{detailStage.label === "Interrupted" ? "Training interrupted:" : "Training error:"}</b>{" "}
                  {selectedJobDetail.error_message}
                </span>
                <button type="button" className="btn small" onClick={() => handleRetryFailedJob(selectedJobDetail)}>
                  Load config &amp; retry
                </button>
              </div>
            )}

            <div className="report-metrics">
              <div className="report-metric">
                <span>Epochs</span>
                <b className="num">{detailProgress ? `${detailProgress.current} / ${detailProgress.total}` : "–"}</b>
              </div>
              <div className="report-metric">
                <span>Val Top-1 Acc</span>
                <b className="num">{formatAccuracy(detailMetrics)}</b>
              </div>
              <div className="report-metric">
                <span>Val Top-5 Acc</span>
                <b className="num">{formatTop5(detailMetrics)}</b>
              </div>
              <div className="report-metric">
                <span>Train Loss</span>
                <b className="num">{formatLoss(detailMetrics, "train")}</b>
              </div>
              <div className="report-metric">
                <span>Val Loss</span>
                <b className="num">{formatLoss(detailMetrics, "val")}</b>
              </div>
              <div className="report-metric">
                <span>Started</span>
                <b style={{ fontSize: "0.85rem" }}>{formatDate(selectedJobDetail.started_at)}</b>
              </div>
              <div className="report-metric">
                <span>Finished</span>
                <b style={{ fontSize: "0.85rem" }}>{formatDate(selectedJobDetail.finished_at)}</b>
              </div>
            </div>

            {jobCurves.length > 0 && (
              <div className="grid-2">
                <div className="panel" style={{ padding: 14 }}>
                  <div className="panel-head"><h3>Loss chart ({jobCurves.length} epochs)</h3></div>
                  <LineChart
                    data={jobCurves}
                    xKey="epoch"
                    xLabel="Epoch"
                    yFormat={(v) => v.toFixed(2)}
                    series={[
                      { key: "train_loss", label: "Train loss", color: "var(--gauge)" },
                      { key: "val_loss", label: "Val loss", color: "var(--review)" },
                    ]}
                  />
                </div>
                <div className="panel" style={{ padding: 14 }}>
                  <div className="panel-head"><h3>Validation accuracy ({jobCurves.length} epochs)</h3></div>
                  <LineChart
                    data={jobCurves.map((c) => ({
                      ...c,
                      acc_pct: c.accuracy_top1 != null ? c.accuracy_top1 * 100 : null,
                    }))}
                    xKey="epoch"
                    xLabel="Epoch"
                    yFormat={(v) => `${v.toFixed(0)}%`}
                    series={[{ key: "acc_pct", label: "Val Top-1 Acc (%)", color: "var(--ok)" }]}
                  />
                </div>
              </div>
            )}

            {selectedJobDetail.progress_messages?.length > 0 && (
              <div>
                <div className="muted" style={{ fontSize: "0.82rem", marginBottom: 6 }}>
                  Training log
                </div>
                <pre
                  style={{
                    margin: 0,
                    padding: "10px 12px",
                    borderRadius: "var(--radius-sm)",
                    border: "1px solid var(--line)",
                    background: "var(--panel)",
                    maxHeight: 240,
                    overflow: "auto",
                    fontSize: "0.8rem",
                    lineHeight: 1.45,
                    whiteSpace: "pre-wrap",
                  }}
                >
                  {selectedJobDetail.progress_messages.join("\n")}
                </pre>
              </div>
            )}
          </div>
        )}
      </section>

      <section className="panel stack">
        <div className="panel-head">
          <div>
            <h2>Registered models &amp; version comparison</h2>
            <span className="muted" style={{ fontSize: "0.85rem" }}>
              Compare validation vs. independent test metrics, view evaluation reports, activate, deactivate, or roll back to any saved version.
            </span>
          </div>
        </div>

        {loading && models.length === 0 ? (
          <LoadingBlock text="Loading registered models…" />
        ) : !productId ? (
          <Empty title="Select a product">
            <p>Choose a product above to view, train, or register its models.</p>
          </Empty>
        ) : models.length === 0 ? (
          <Empty title="No models registered for this product">
            <p>Train a model above or register an existing best.pt checkpoint.</p>
          </Empty>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Version</th>
                  <th>Arch</th>
                  <th>Status</th>
                  <th className="right">Val Acc</th>
                  <th className="right">Test Acc</th>
                  <th className="right">Macro F1</th>
                  <th className="right">Train / Val Loss</th>
                  <th>Created</th>
                  <th className="right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.id}>
                    <td>
                      <b>{m.name}</b>
                      <div className="muted" style={{ fontSize: "0.75rem", maxWidth: 240, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={m.file_path}>
                        <code>{m.file_path}</code>
                      </div>
                    </td>
                    <td className="num">v{m.version}</td>
                    <td><code>{m.architecture || "–"}</code></td>
                    <td>
                      {m.is_active ? (
                        <span className="chip ok">Active</span>
                      ) : m.file_exists ? (
                        <span className="chip">Inactive</span>
                      ) : (
                        <span className="chip ng">Missing file</span>
                      )}
                    </td>
                    <td className="right num">
                      {m.val_accuracy != null ? `${(m.val_accuracy * 100).toFixed(1)}%` : formatAccuracy(m.metrics)}
                    </td>
                    <td className="right num">
                      {m.test_accuracy != null ? `${(m.test_accuracy * 100).toFixed(2)}%` : "–"}
                    </td>
                    <td className="right num">
                      {m.macro_f1 != null ? m.macro_f1.toFixed(4) : "–"}
                    </td>
                    <td className="right num muted">
                      {formatLoss(m.metrics, "train")} / {formatLoss(m.metrics, "val")}
                    </td>
                    <td className="muted" style={{ fontSize: "0.84rem" }}>
                      {formatDate(m.created_at)}
                    </td>
                    <td className="right">
                      <div className="actions" style={{ justifyContent: "flex-end" }}>
                        <button className="btn small" onClick={() => setEvalModel(m)}>
                          <ChartIcon size={13} /> Evaluation
                        </button>
                        {m.is_active ? (
                          <>
                            <button className="btn small" onClick={() => navigate("inspect", { product: productId })}>
                              Inspect
                            </button>
                            <button
                              className="btn small danger"
                              disabled={activatingId === m.id}
                              onClick={() => handleDeactivate(m)}
                            >
                              Deactivate
                            </button>
                          </>
                        ) : (
                          <button
                            className="btn small primary"
                            disabled={!m.file_exists || activatingId === m.id}
                            onClick={() => handleActivate(m)}
                          >
                            {activatingId === m.id ? "Activating…" : activeModel ? "Rollback / Activate" : "Activate"}
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {showRegister && (
        <Modal onClose={() => setShowRegister(false)} label="Register trained model" size="sm">
          <div className="annotation-modal-head">
            <div>
              <h2>Register trained model</h2>
              <p className="muted">Link an existing YOLO .pt checkpoint to {selectedProduct?.name}</p>
            </div>
            <button type="button" className="icon-btn" onClick={() => setShowRegister(false)} aria-label="Close">
              <CloseIcon size={16} />
            </button>
          </div>
          <form className="stack" onSubmit={handleRegister}>
            {regError && <ErrorNote error={regError} />}
            <label className="field">
              Model name
              <input
                required
                value={regForm.name}
                onChange={(e) => setRegForm((f) => ({ ...f, name: e.target.value }))}
                placeholder="e.g. tyre-yolov8n-cls"
              />
            </label>
            <label className="field">
              Version
              <input
                value={regForm.version}
                onChange={(e) => setRegForm((f) => ({ ...f, version: e.target.value }))}
                placeholder="1"
              />
            </label>
            <label className="field">
              Weights file path (.pt)
              <input
                required
                value={regForm.file_path}
                onChange={(e) => setRegForm((f) => ({ ...f, file_path: e.target.value }))}
                placeholder="trained_models/tyre/run_20261128_093837/train/weights/best.pt"
              />
            </label>
            <div className="actions" style={{ justifyContent: "flex-end" }}>
              <button type="button" className="btn" onClick={() => setShowRegister(false)}>Cancel</button>
              <button type="submit" className="btn primary" disabled={regBusy}>
                <CpuIcon size={15} /> {regBusy ? "Registering…" : "Register model"}
              </button>
            </div>
          </form>
        </Modal>
      )}

      {evalModel && (
        <ModelEvaluationModal
          model={evalModel}
          onClose={() => setEvalModel(null)}
          onEvaluated={() => loadForProduct(productId)}
        />
      )}

      <ConfirmModal
        open={Boolean(confirmAction)}
        title={confirmAction?.title}
        message={confirmAction?.message}
        confirmLabel={confirmAction?.confirmLabel}
        tone={confirmAction?.tone || "primary"}
        busy={Boolean(activatingId)}
        onConfirm={executeModelSwitch}
        onCancel={() => setConfirmAction(null)}
      />
    </div>
  );
}
