const BASE = import.meta.env.VITE_API_URL ?? "";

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

  products: () => request("/api/products"),
  createProduct: (body) => request("/api/products", { method: "POST", body }),
  updateProduct: (id, body) => request(`/api/products/${id}`, { method: "PATCH", body }),
  deleteProduct: (id) => request(`/api/products/${id}`, { method: "DELETE" }),
  categories: (id) => request(`/api/products/${id}/categories`),
  imageAnnotations: (id) => request(`/api/images/${id}/annotations`),
  saveImageAnnotations: (id, body) => request(`/api/images/${id}/annotations`, { method: "PUT", body }),

  datasets: (productId) => request(`/api/datasets${qs({ product_id: productId })}`),
  createDataset: (body) => request("/api/datasets", { method: "POST", body }),
  deleteDataset: (id, force) => request(`/api/datasets/${id}${qs({ force: force ? "true" : "" })}`, { method: "DELETE" }),
  consistency: (id) => request(`/api/datasets/${id}/consistency`),
  splitPreview: (id) => request(`/api/datasets/${id}/split-preview`),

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
};
