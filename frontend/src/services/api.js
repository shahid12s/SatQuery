export const DEFAULT_API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export class ApiError extends Error {
  constructor(message, { status = 0, detail = null, payload = null, isNetworkError = false } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
    this.payload = payload;
    this.isNetworkError = isNetworkError;
  }
}

export async function apiRequest(
  path,
  { method = 'GET', body = null, baseUrl = DEFAULT_API_BASE_URL, timeoutMs = 30000 } = {}
) {
  const cleanBase = baseUrl.replace(/\/+$/, '');
  const url = `${cleanBase}${path}`;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(url, {
      method,
      body,
      signal: controller.signal,
    });

    clearTimeout(timer);

    const contentType = response.headers.get('content-type') || '';
    const isJson = contentType.includes('application/json');
    const payload = isJson ? await response.json() : await response.text();

    if (!response.ok) {
      const errorMsg =
        (isJson && (payload?.error || payload?.detail)) ||
        `Backend returned HTTP ${response.status}`;
      throw new ApiError(
        typeof errorMsg === 'string' ? errorMsg : `Request failed (${response.status})`,
        {
          status: response.status,
          detail: isJson ? payload?.detail : payload,
          payload: isJson ? payload : null,
        }
      );
    }

    return payload;
  } catch (err) {
    clearTimeout(timer);
    if (err instanceof ApiError) {
      throw err;
    }
    if (err?.name === 'AbortError') {
      throw new ApiError(
        `Request timed out after ${Math.round(timeoutMs / 1000)}s while contacting ${cleanBase}.`,
        { isNetworkError: true }
      );
    }
    throw new ApiError(
      `Unable to reach FastAPI backend at ${cleanBase}. Verify the server is running.`,
      { isNetworkError: true }
    );
  }
}
