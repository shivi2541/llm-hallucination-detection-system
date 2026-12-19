const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export function getApiBaseUrl() {
  return API_BASE_URL;
}

async function requestJson(path, options = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      ...options,
    });
  } catch {
    throw new Error(
      `Unable to reach the backend server at ${API_BASE_URL}. Confirm FastAPI is running and CORS is enabled.`
    );
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const detail =
      data?.detail || data?.error || `Request failed with HTTP ${response.status}`;
    const error = new Error(detail);
    error.status = response.status;
    throw error;
  }
  return data;
}

export function fetchHealth() {
  return requestJson("/health", { method: "GET" });
}

export function detectHallucination(payload) {
  return requestJson("/api/v1/detect", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchDatasets() {
  return requestJson("/api/v1/datasets", { method: "GET" });
}

export function runDatasetEvaluation(payload) {
  return requestJson("/api/v1/evaluate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function startDatasetEvaluation(payload) {
  return requestJson("/api/v1/evaluate/start", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchEvaluationStatus(jobId) {
  return requestJson(`/api/v1/evaluate/status/${encodeURIComponent(jobId)}`, {
    method: "GET",
  });
}
