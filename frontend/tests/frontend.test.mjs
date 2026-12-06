import test from "node:test";
import assert from "node:assert/strict";

import { api, ApiError } from "../src/api.js";
import {
  formatAccuracy,
  formatDuration,
  formatJobStage,
  formatLoss,
  formatPct,
  formatTop5,
  parseEpochProgress,
  resolveJobLiveMetrics,
  resolveJobProgress,
  sortedProbRows,
  statusLabel,
  validateInspectionFile,
  validateTrainingForm,
} from "../src/utils.js";

test("Inspect file validation rejects unsupported, empty, and oversized files", () => {
  assert.match(validateInspectionFile(null), /Select an image/);
  assert.match(validateInspectionFile({ name: "notes.txt", size: 120 }, 10), /unsupported file type/i);
  assert.match(validateInspectionFile({ name: "empty.png", size: 0 }, 10), /empty/i);
  assert.match(validateInspectionFile({ name: "huge.jpg", size: 11 * 1024 * 1024 }, 10), /exceeds the 10 MB/i);
  assert.equal(validateInspectionFile({ name: "PART.WEBP", size: 2048 }, 10), null);
});

test("Inspection result formatting helpers handle OK/NG and probabilities", () => {
  assert.equal(statusLabel("OK"), "OK — GOOD");
  assert.equal(statusLabel("NG"), "NG — DEFECTIVE");
  assert.equal(formatPct(0.9584), "95.8%");
  assert.equal(formatPct(null), "–");
  assert.deepEqual(sortedProbRows({ good: 0.1234, defective: 0.8766 }), [
    { label: "defective", value: 87.7 },
    { label: "good", value: 12.3 },
  ]);
});

test("Training form validation catches invalid bounds", () => {
  const valid = { image_size: 224, batch_size: 16, epochs: 20, patience: 5 };
  assert.equal(validateTrainingForm(valid), null);
  assert.match(validateTrainingForm({ ...valid, image_size: 16 }), /Image size/);
  assert.match(validateTrainingForm({ ...valid, batch_size: 0 }), /Batch size/);
  assert.match(validateTrainingForm({ ...valid, epochs: 0 }), /Epochs/);
  assert.match(validateTrainingForm({ ...valid, patience: -1 }), /Patience/);
});

test("Training metrics & epoch progress helpers parse Ultralytics keys honestly", () => {
  const metrics = {
    "metrics/accuracy_top1": 0.9588,
    "metrics/accuracy_top5": 1.0,
    train_loss: 0.12658,
    val_loss: 0.25277,
  };
  assert.equal(formatAccuracy(metrics), "95.9%");
  assert.equal(formatTop5(metrics), "100.0%");
  assert.equal(formatLoss(metrics, "train"), "0.1266");
  assert.equal(formatLoss(metrics, "val"), "0.2528");
  assert.equal(formatDuration(125), "2m 5s");
  assert.equal(formatDuration(null), "–");

  assert.deepEqual(
    parseEpochProgress(["[1/5] Validating...", "  Epoch 3/10 · loss=0.2500 · acc_top1=90.0%"]),
    { current: 3, total: 10 },
  );
  assert.equal(parseEpochProgress(["[1/5] Validating dataset structure..."]), null);

  assert.deepEqual(formatJobStage({ current_stage: "interrupted", status: "failed" }), {
    label: "Interrupted",
    chip: "ng",
  });
  assert.deepEqual(formatJobStage({ current_stage: "validating_model", status: "running" }), {
    label: "Validating model",
    chip: "warn",
  });
  assert.deepEqual(
    resolveJobProgress({ current_epoch: 2, total_epochs: 3, progress_pct: 66.7 }),
    { current: 2, total: 3, pct: 66.7 },
  );
  const live = resolveJobLiveMetrics({ train_loss: 0.21, val_loss: 0.19, val_accuracy: 0.94 });
  assert.equal(formatAccuracy(live), "94.0%");
  assert.equal(formatLoss(live, "train"), "0.2100");
  assert.equal(formatLoss(live, "val"), "0.1900");
});

test("API client builds training/inspection requests and surfaces backend errors", async () => {
  const calls = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options });
    if (url.includes("/api/training/validate-dataset")) {
      return new Response(JSON.stringify({ valid: true, class_names: ["good", "defective"], errors: [], warnings: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (url.includes("/api/inspections") && options.method === "POST") {
      return new Response(
        JSON.stringify({ error: { code: "no_active_model", message: "No active model is configured for product 1." } }),
        { status: 404, headers: { "Content-Type": "application/json" } },
      );
    }
    return new Response(JSON.stringify({ id: 7, status: "running" }), {
      status: 202,
      headers: { "Content-Type": "application/json" },
    });
  };

  try {
    const val = await api.validateTrainingDataset({ product_id: 2, dataset_id: 5, label_mode: "auto" });
    assert.equal(val.valid, true);
    assert.equal(calls[0].url, "/api/training/validate-dataset?product_id=2&dataset_id=5&label_mode=auto");
    assert.equal(calls[0].options.method, "POST");

    const job = await api.startTraining({ product_id: 2, dataset_id: 5, epochs: 10 });
    assert.equal(job.id, 7);
    assert.equal(calls[1].url, "/api/training/jobs");

    await assert.rejects(
      () => api.runInspection(1, new Blob(["x"], { type: "image/png" })),
      (err) => err instanceof ApiError && err.status === 404 && err.code === "no_active_model",
    );

    await api.deactivateModel(3, 2);
    assert.equal(calls[3].url, "/api/models/3/deactivate?product_id=2");
    assert.equal(calls[3].options.method, "POST");

    await api.registerFilesystemDataset({ product_id: 2, source_path: "dataset/tyre" });
    assert.equal(calls[4].url, "/api/datasets/filesystem");
    assert.equal(calls[4].options.method, "POST");

    await api.inspections({ product_id: 2, result: "NG", sort: "confidence_desc", search: "defective" });
    assert.match(calls[5].url, /\/api\/inspections\?/);
    assert.match(calls[5].url, /sort=confidence_desc/);
    assert.match(calls[5].url, /search=defective/);
  } finally {
    globalThis.fetch = origFetch;
  }
});
