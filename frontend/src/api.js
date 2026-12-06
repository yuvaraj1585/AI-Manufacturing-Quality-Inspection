const BASE = (typeof import.meta !== "undefined" && import.meta.env?.VITE_API_URL) ?? "";

export class ApiError extends Error {
  constructor(message, status, code, details) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function request(path, { method = "GET", body, form } = {}) {
  const options = { method, headers: {} };
  if (form) {
    options.body = form; // browser sets the multipart boundary
  } else if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(BASE + path, options);
  } catch {
    throw new ApiError("Cannot reach the backend. Check that it is running on port 8000.", 0, "network_error");
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const err = data?.error;
    let message = err?.message ?? `Request failed (${response.status})`;
    if (Array.isArray(err?.details) && err.details.length > 0) {
      const detailText = err.details.map((d) => d.message || d.field).filter(Boolean).join(" ");
      if (detailText) message = `${message} ${detailText}`;
    }
    throw new ApiError(message, response.status, err?.code, err?.details);
  }
  return data;
}

const qs = (params = {}) => {
  const q = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== "") q.set(k, v);
  });
  const s = q.toString();
  return s ? `?${s}` : "";
};

export const assetUrl = (path) => BASE + path;

export const api = {
  health: () => request("/api/health"),
  info: () => request("/api/info"),
  stats: (params) => request(`/api/stats${qs(params)}`),

  products: (search) => request(`/api/products${qs({ search })}`),
  product: (id) => request(`/api/products/${id}`),
  createProduct: (body) => request("/api/products", { method: "POST", body }),
  updateProduct: (id, body) => request(`/api/products/${id}`, { method: "PATCH", body }),
  uploadProductImage: (id, file) => {
    const form = new FormData();
    form.append("file", file);
    return request(`/api/products/${id}/image`, { method: "POST", form });
  },
  deleteProduct: (id) => request(`/api/products/${id}`, { method: "DELETE" }),
  categories: (id) => request(`/api/products/${id}/categories`),
  createCategory: (productId, body) => request(`/api/products/${productId}/categories`, { method: "POST", body }),
  updateCategory: (productId, categoryId, body) => request(`/api/products/${productId}/categories/${categoryId}`, { method: "PATCH", body }),
  deleteCategory: (productId, categoryId, force) => request(`/api/products/${productId}/categories/${categoryId}${qs({ force: force ? "true" : "" })}`, { method: "DELETE" }),
  imageAnnotations: (id) => request(`/api/images/${id}/annotations`),
  saveImageAnnotations: (id, body) => request(`/api/images/${id}/annotations`, { method: "PUT", body }),

  datasets: (productId) => request(`/api/datasets${qs({ product_id: productId })}`),
  dataset: (id) => request(`/api/datasets/${id}`),
  createDataset: (body) => request("/api/datasets", { method: "POST", body }),
  updateDataset: (id, body) => request(`/api/datasets/${id}`, { method: "PATCH", body }),
  registerFilesystemDataset: (body) => request("/api/datasets/filesystem", { method: "POST", body }),
  syncFilesystemDatasets: () => request("/api/datasets/sync-filesystem", { method: "POST" }),
  deleteDataset: (id, force) => request(`/api/datasets/${id}${qs({ force: force ? "true" : "" })}`, { method: "DELETE" }),
  consistency: (id) => request(`/api/datasets/${id}/consistency`),
  splitPreview: (id) => request(`/api/datasets/${id}/split-preview`),
  validateDataset: (id) => request(`/api/datasets/${id}/validate`, { method: "POST" }),
  datasetValidation: (id) => request(`/api/datasets/${id}/validation`),
  exportDataset: (id) => request(`/api/datasets/${id}/export`, { method: "POST" }),

  images: (params) => request(`/api/images${qs(params)}`),
  updateImage: (id, body) => request(`/api/images/${id}`, { method: "PATCH", body }),
  deleteImage: (id) => request(`/api/images/${id}`, { method: "DELETE" }),
  uploadImages: (datasetId, files, sampleId) => {
    const form = new FormData();
    if (sampleId) form.append("sample_id", sampleId);
    if (files.length === 1) {
      form.append("file", files[0]);
      return request(`/api/datasets/${datasetId}/images`, { method: "POST", form }).then((image) => ({
        accepted: [image], rejected: [], accepted_count: 1, rejected_count: 0,
      }));
    }
    files.forEach((f) => form.append("files", f));
    return request(`/api/datasets/${datasetId}/images/batch`, { method: "POST", form }).catch((err) => {
      // All-rejected batches come back as 422 with the per-file reasons in details.
      if (err.code === "all_files_rejected" && err.details) return err.details;
      throw err;
    });
  },

  trainingJobs: (productId) => request(`/api/training/jobs${qs({ product_id: productId })}`),
  trainingJob: (id) => request(`/api/training/jobs/${id}`),
  trainingMetrics: (id) => request(`/api/training/jobs/${id}/metrics`),
  trainingCurves: (id) => request(`/api/training/jobs/${id}/curves`),
  validateTrainingDataset: (params) => request(`/api/training/validate-dataset${qs(params)}`, { method: "POST" }),
  startTraining: (body) => request("/api/training/jobs", { method: "POST", body }),

  models: (productId) => request(`/api/models${qs({ product_id: productId })}`),
  activeModel: (productId) => request(`/api/models/active${qs({ product_id: productId })}`),
  registerModel: (body) => request("/api/models", { method: "POST", body }),
  activateModel: (modelId, productId) =>
    request(`/api/models/${modelId}/activate${qs({ product_id: productId })}`, { method: "POST" }),
  deactivateModel: (modelId, productId) =>
    request(`/api/models/${modelId}/deactivate${qs({ product_id: productId })}`, { method: "POST" }),
  modelEvaluation: (modelId) => request(`/api/models/${modelId}/evaluation`),
  evaluateModel: (modelId) => request(`/api/models/${modelId}/evaluate`, { method: "POST" }),

  inspections: (params) => request(`/api/inspections${qs(params)}`),
  inspection: (id) => request(`/api/inspections/${id}`),
  runInspection: (productId, file) => {
    const form = new FormData();
    form.append("product_id", productId);
    form.append("file", file);
    return request("/api/inspections", { method: "POST", form });
  },
};
