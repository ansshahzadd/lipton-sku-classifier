// Thin client for the FastAPI backend in ../backend. See backend/README.md
// for what it expects (model weights + data files) before it can classify
// anything.

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

async function request(path, options) {
  let res;
  try {
    res = await fetch(`${API_BASE}${path}`, options);
  } catch {
    throw new Error(`Could not reach the backend at ${API_BASE}. Is it running (uvicorn main:app)?`);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (body?.detail) detail = body.detail;
    } catch {
      // response wasn't JSON — keep statusText
    }
    throw new Error(detail);
  }
  return res.json();
}

export function uploadImage(file, progressId) {
  const form = new FormData();
  form.append("file", file);
  if (progressId) form.append("progress_id", progressId);
  return request("/api/images", { method: "POST", body: form });
}

export function getUploadProgress(progressId) {
  return request(`/api/upload-progress/${encodeURIComponent(progressId)}`);
}

export function listImages(status) {
  const qs = status ? `?status=${encodeURIComponent(status)}` : "";
  return request(`/api/images${qs}`);
}

export function getImage(id) {
  return request(`/api/images/${id}`);
}

export function getDashboard() {
  return request("/api/dashboard");
}

export function reviewDetection(detectionId, action) {
  return request(`/api/detections/${detectionId}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action }),
  });
}
