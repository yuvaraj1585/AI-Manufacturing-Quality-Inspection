export const ALLOWED_IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];

export function validateInspectionFile(file, maxMb) {
  if (!file) return "Select an image file to inspect.";
  const name = file.name || "";
  const dotIdx = name.lastIndexOf(".");
  const ext = dotIdx >= 0 ? name.slice(dotIdx).toLowerCase() : "";
  if (!ALLOWED_IMAGE_EXTENSIONS.includes(ext)) {
    return `'${name}' has an unsupported file type. Allowed types: JPG, JPEG, PNG, WEBP.`;
  }
  if (file.size === 0) {
    return `'${name}' is empty and cannot be inspected.`;
  }
  if (maxMb && file.size > maxMb * 1024 * 1024) {
    return `'${name}' exceeds the ${maxMb} MB upload limit.`;
  }
  return null;
}

export function formatPct(confidence) {
  if (typeof confidence !== "number" || !Number.isFinite(confidence)) return "–";
  return `${(confidence * 100).toFixed(1)}%`;
}

export function statusLabel(result) {
  if (result === "OK") return "OK — GOOD";
  if (result === "NG") return "NG — DEFECTIVE";
  return result || "–";
}

export function sortedProbRows(probabilities) {
  if (!probabilities || typeof probabilities !== "object") return [];
  return Object.entries(probabilities)
    .sort((a, b) => b[1] - a[1])
    .map(([label, score]) => ({ label, value: Math.round(score * 1000) / 10 }));
}

export function validateTrainingForm(form) {
  const imageSize = Number(form.image_size);
  const batchSize = Number(form.batch_size);
  const epochs = Number(form.epochs);
  const patience = Number(form.patience);

  if (!Number.isInteger(imageSize) || imageSize < 32 || imageSize > 1280) {
    return "Image size must be an integer between 32 and 1280.";
  }
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 256) {
    return "Batch size must be an integer between 1 and 256.";
  }
  if (!Number.isInteger(epochs) || epochs < 1 || epochs > 1000) {
    return "Epochs must be an integer between 1 and 1000.";
  }
  if (!Number.isInteger(patience) || patience < 0 || patience > 200) {
    return "Patience must be an integer between 0 and 200.";
  }
  return null;
}

export function pickMetric(metrics, keys) {
  if (!metrics || typeof metrics !== "object") return null;
  for (const k of keys) {
    if (typeof metrics[k] === "number" && Number.isFinite(metrics[k])) {
      return metrics[k];
    }
  }
  return null;
}

export function formatAccuracy(metrics) {
  const raw = pickMetric(metrics, [
    "metrics/accuracy_top1(B)",
    "metrics/accuracy_top1",
    "metrics_accuracy_top1",
    "top1_accuracy",
    "top1",
  ]);
  if (raw === null) return "–";
  return `${(raw * 100).toFixed(1)}%`;
}

export function formatTop5(metrics) {
  const raw = pickMetric(metrics, [
    "metrics/accuracy_top5(B)",
    "metrics/accuracy_top5",
    "metrics_accuracy_top5",
    "top5_accuracy",
    "top5",
  ]);
  if (raw === null) return "–";
  return `${(raw * 100).toFixed(1)}%`;
}

export function formatLoss(metrics, kind) {
  const keys = kind === "train"
    ? ["train_loss", "train/loss", "train/cls_loss"]
    : ["val_loss", "val/loss", "val/cls_loss"];
  const raw = pickMetric(metrics, keys);
  return raw === null ? "–" : raw.toFixed(4);
}

export function formatDuration(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) return "–";
  if (seconds < 60) return `${seconds.toFixed(1)}s`;
  const mins = Math.floor(seconds / 60);
  const rem = Math.round(seconds % 60);
  return `${mins}m ${rem}s`;
}

export function parseEpochProgress(messages) {
  if (!Array.isArray(messages)) return null;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const m = /Epoch\s+(\d+)\s*\/\s*(\d+)/i.exec(messages[i]);
    if (m) {
      const current = Number(m[1]);
      const total = Number(m[2]);
      if (total > 0) {
        return { current: Math.min(current, total), total };
      }
    }
  }
  return null;
}

const STAGE_DISPLAY = {
  queued: { label: "Queued", chip: "warn" },
  pending: { label: "Queued", chip: "warn" },
  validating: { label: "Validating", chip: "warn" },
  starting: { label: "Starting", chip: "warn" },
  training: { label: "Training", chip: "warn" },
  running: { label: "Training", chip: "warn" },
  validating_model: { label: "Validating model", chip: "warn" },
  completed: { label: "Completed", chip: "ok" },
  failed: { label: "Failed", chip: "ng" },
  interrupted: { label: "Interrupted", chip: "ng" },
};

export function formatJobStage(job) {
  if (!job) return { label: "Unknown", chip: "" };
  const raw = String(job.current_stage || job.live_status || job.status || "").toLowerCase();
  if (STAGE_DISPLAY[raw]) return STAGE_DISPLAY[raw];
  const fallback = String(job.live_status || job.status || "unknown").toLowerCase();
  return STAGE_DISPLAY[fallback] || { label: fallback, chip: "" };
}

export function resolveJobProgress(job) {
  if (!job) return null;
  const totalEpochs = typeof job.total_epochs === "number" && job.total_epochs > 0 ? job.total_epochs : null;
  const currentEpoch = typeof job.current_epoch === "number" && job.current_epoch >= 0 ? job.current_epoch : null;
  if (totalEpochs !== null && currentEpoch !== null) {
    const pct = typeof job.progress_pct === "number"
      ? Math.round(job.progress_pct * 10) / 10
      : Math.round((Math.min(currentEpoch, totalEpochs) / totalEpochs) * 1000) / 10;
    return { current: Math.min(currentEpoch, totalEpochs), total: totalEpochs, pct };
  }
  const parsed = parseEpochProgress(job.progress_messages);
  if (parsed) {
    return {
      ...parsed,
      pct: Math.round((parsed.current / parsed.total) * 1000) / 10,
    };
  }
  return null;
}

export function resolveJobLiveMetrics(job) {
  if (!job) return {};
  const metrics = { ...(job.result_summary?.metrics || {}), ...(job.metrics || {}) };
  if (typeof job.train_loss === "number" && metrics.train_loss === undefined) {
    metrics.train_loss = job.train_loss;
  }
  if (typeof job.val_loss === "number" && metrics.val_loss === undefined) {
    metrics.val_loss = job.val_loss;
  }
  if (typeof job.val_accuracy === "number" && metrics.top1_accuracy === undefined) {
    metrics.top1_accuracy = job.val_accuracy;
  }
  return metrics;
}

