// Tokens for the signed-in session.
//
// Kept in localStorage so a reload or a second tab stays signed in. The backend rotates the
// refresh token on every use and treats a replayed (already rotated) token as theft, revoking
// the whole session. Two tabs refreshing with the same token would trigger that, so refreshing
// is serialised across tabs with a Web Lock, and each tab re-reads storage inside the lock:
// if another tab already refreshed, it adopts those tokens instead of refreshing again.
//
// Trade-off: tokens in localStorage are readable by any script on the page, so the app must not
// render untrusted HTML (it doesn't: all document text goes through React's escaping).

import type { TokenPair } from "./types";

const KEY = "rag.session";
const EARLY_MS = 60_000; // refresh a minute before the access token expires

export interface Session {
  accessToken: string;
  refreshToken: string;
  expiresAt: number; // epoch ms
}

type Listener = (session: Session | null) => void;
const listeners = new Set<Listener>();

function read(): Session | null {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as Session) : null;
  } catch {
    return null;
  }
}

let current: Session | null = read();

function emit(): void {
  for (const listener of listeners) listener(current);
}

// Another tab signed in, refreshed or signed out.
if (typeof window !== "undefined") {
  window.addEventListener("storage", (e) => {
    if (e.key !== KEY) return;
    current = read();
    emit();
  });
}

export function getSession(): Session | null {
  return current;
}

export function onSessionChange(listener: Listener): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function setTokens(tokens: TokenPair): Session {
  current = {
    accessToken: tokens.access_token,
    refreshToken: tokens.refresh_token,
    expiresAt: Date.now() + tokens.expires_in * 1000,
  };
  try {
    localStorage.setItem(KEY, JSON.stringify(current));
  } catch {
    // Storage blocked (private mode): the session lasts until the page closes.
  }
  emit();
  return current;
}

export function clearSession(): void {
  current = null;
  try {
    localStorage.removeItem(KEY);
  } catch {
    // ignore
  }
  emit();
}

export function isFresh(session: Session | null): session is Session {
  return !!session && session.expiresAt - Date.now() > EARLY_MS;
}

/** Run `fn` while holding a lock shared by all tabs of this origin (if the browser has one). */
export async function withRefreshLock<T>(fn: () => Promise<T>): Promise<T> {
  if (typeof navigator !== "undefined" && navigator.locks) {
    return navigator.locks.request("rag.refresh", fn);
  }
  return fn();
}

/** Re-read storage: another tab may have refreshed while this one waited for the lock. */
export function reloadSession(): Session | null {
  current = read() ?? current;
  return current;
}
