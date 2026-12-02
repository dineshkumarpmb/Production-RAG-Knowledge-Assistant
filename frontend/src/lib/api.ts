import {
  clearSession,
  getSession,
  isFresh,
  reloadSession,
  setTokens,
  withRefreshLock,
} from "./session";
import type { TokenPair } from "./types";

export const API_BASE: string = import.meta.env.VITE_API_URL ?? "/api";

/** An error answer from the API: `{code, message, request_id}`, or a network failure. */
export class ApiError extends Error {
  constructor(
    readonly status: number, // 0 = no response (network down, aborted)
    readonly code: string,
    message: string,
    readonly requestId: string | null = null,
    readonly retryAfter: number | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function toApiError(response: Response): Promise<ApiError> {
  const requestId = response.headers.get("X-Request-ID");
  const retryAfter = Number(response.headers.get("Retry-After")) || null;
  let code = `http_${response.status}`;
  let message = response.statusText || "Request failed.";
  try {
    const body = (await response.json()) as { code?: string; message?: string };
    code = body.code ?? code;
    message = body.message ?? message;
  } catch {
    // not JSON
  }
  if (response.status === 429 && retryAfter) {
    message = `${message} Try again in ${retryAfter} s.`;
  }
  return new ApiError(response.status, code, message, requestId, retryAfter);
}

let refreshing: Promise<string | null> | null = null;

/** A valid access token, refreshing it first if it is about to expire. Null = signed out. */
async function accessToken(force = false): Promise<string | null> {
  const session = getSession();
  if (!session) return null;
  if (!force && isFresh(session)) return session.accessToken;
  // One refresh at a time in this tab (refreshing ??=) and across tabs (the lock).
  refreshing ??= withRefreshLock(async () => {
    const latest = reloadSession();
    if (!latest) return null;
    if (latest.accessToken !== session.accessToken && isFresh(latest)) {
      return latest.accessToken; // another tab refreshed while we waited
    }
    const response = await fetch(`${API_BASE}/auth/refresh`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: latest.refreshToken }),
    }).catch(() => null);
    if (response === null) return latest.accessToken; // offline: let the request itself fail
    if (!response.ok) {
      clearSession(); // revoked, expired or replayed: sign in again
      return null;
    }
    return setTokens((await response.json()) as TokenPair).accessToken;
  }).finally(() => {
    refreshing = null;
  });
  return refreshing;
}

/**
 * fetch() against the API with the bearer token. On a 401 the token is refreshed once and the
 * request repeated (safe: the server rejected it before doing anything). Returns the raw
 * Response so callers can stream it; throws ApiError for error statuses.
 */
export async function apiFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const send = async (token: string | null): Promise<Response> => {
    const headers = new Headers(init.headers);
    if (token) headers.set("Authorization", `Bearer ${token}`);
    try {
      return await fetch(`${API_BASE}${path}`, { ...init, headers });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") throw err;
      throw new ApiError(0, "network_error", "Cannot reach the server. Is the API running?");
    }
  };

  let response = await send(await accessToken());
  if (response.status === 401 && getSession()) {
    const token = await accessToken(true);
    if (token) response = await send(token);
  }
  if (!response.ok) {
    const error = await toApiError(response);
    if (response.status === 401) clearSession();
    throw error;
  }
  return response;
}

async function json<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await apiFetch(path, init);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

const body = (method: string, data: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data),
});

export const api = {
  get: <T>(path: string) => json<T>(path),
  post: <T>(path: string, data: unknown = {}) => json<T>(path, body("POST", data)),
  put: <T>(path: string, data: unknown = {}) => json<T>(path, body("PUT", data)),
  patch: <T>(path: string, data: unknown) => json<T>(path, body("PATCH", data)),
  delete: <T = void>(path: string) => json<T>(path, { method: "DELETE" }),
  upload: <T>(path: string, form: FormData) => json<T>(path, { method: "POST", body: form }),
};

// --- sign-in (no bearer token involved) -------------------------------------------------------

async function tokenRequest(path: string, init: RequestInit): Promise<void> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiError(0, "network_error", "Cannot reach the server. Is the API running?");
  }
  if (!response.ok) throw await toApiError(response);
  setTokens((await response.json()) as TokenPair);
}

export function login(email: string, password: string): Promise<void> {
  // OAuth2 password flow: form fields, `username` is the email.
  const form = new URLSearchParams({ username: email, password });
  return tokenRequest("/auth/login", { method: "POST", body: form });
}

export function register(organisation: string, email: string, password: string): Promise<void> {
  return tokenRequest("/auth/register", body("POST", { organisation, email, password }));
}

export async function logout(): Promise<void> {
  const session = getSession();
  clearSession();
  if (session) {
    // Revoke on the server too; signing out locally must not wait for it or fail because of it.
    void fetch(`${API_BASE}/auth/logout`, body("POST", { refresh_token: session.refreshToken })).catch(
      () => undefined,
    );
  }
}
