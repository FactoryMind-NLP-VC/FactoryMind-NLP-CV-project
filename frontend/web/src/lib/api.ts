const RAW_BASE = (process.env.NEXT_PUBLIC_API_URL || "").trim().replace(/\/+$/, "");
export const API_BASE = RAW_BASE || "/api";

function buildUrl(path: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  if (RAW_BASE) {
    const prefixed = normalized.startsWith("/v1/") || normalized === "/v1" ? normalized : `/v1${normalized}`;
    return `${RAW_BASE}${prefixed}`;
  }
  // Use Next.js same-origin rewrite (/api/:path* -> ${FM_API}/v1/:path*) to avoid CORS / localhost-vs-127.0.0.1 issues
  const stripped = normalized.startsWith("/v1/") ? normalized.slice(3) : normalized;
  return `/api${stripped}`;
}

export interface ApiRequestOptions extends RequestInit {
  timeoutMs?: number;
}

export async function apiRequest<T = any>(
  path: string,
  tenantId: string = "tenant_demo",
  options: ApiRequestOptions = {}
): Promise<T> {
  const { timeoutMs = 60000, signal: externalSignal, ...fetchOpts } = options;
  const method = (fetchOpts.method || "GET").toUpperCase();
  const url = buildUrl(path);

  const headers = new Headers(fetchOpts.headers || {});
  if (tenantId) {
    headers.set("X-Tenant-ID", tenantId);
  }
  const isFormData = typeof FormData !== "undefined" && fetchOpts.body instanceof FormData;
  if (!isFormData && fetchOpts.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const controller = new AbortController();
  const timer = timeoutMs > 0 ? setTimeout(() => controller.abort(), timeoutMs) : null;
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener("abort", () => controller.abort(), { once: true });
    }
  }

  let resp: Response;
  try {
    resp = await fetch(url, {
      ...fetchOpts,
      method,
      headers,
      signal: controller.signal,
    });
  } catch (err: any) {
    if (err?.name === "AbortError") {
      throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s (${method} ${url})`);
    }
    const cause = err?.message || "Network error";
    throw new Error(
      `Network error calling ${method} ${url}: ${cause}. Verify FastAPI is running on http://127.0.0.1:8000.`
    );
  } finally {
    if (timer) clearTimeout(timer);
  }

  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const errJson = await resp.json();
      if (errJson?.detail) {
        detail = typeof errJson.detail === "string" ? errJson.detail : JSON.stringify(errJson.detail);
      }
    } catch {
      const text = await resp.text().catch(() => "");
      if (text) detail = text;
    }
    throw new Error(`${method} ${url} failed (HTTP ${resp.status}): ${detail}`);
  }

  const contentType = resp.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    return (await resp.json()) as T;
  }
  return (await resp.text()) as unknown as T;
}

export async function downloadPdfReport(
  investigationId: string,
  tenantId: string = "tenant_demo"
): Promise<void> {
  const url = buildUrl(`/investigations/${encodeURIComponent(investigationId)}/export`);
  const resp = await fetch(url, {
    method: "GET",
    headers: tenantId ? { "X-Tenant-ID": tenantId } : undefined,
  });
  if (!resp.ok) {
    throw new Error(`GET ${url} failed (HTTP ${resp.status} ${resp.statusText})`);
  }
  const blob = await resp.blob();
  const objUrl = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = objUrl;
  a.download = `${investigationId}.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(objUrl);
}
