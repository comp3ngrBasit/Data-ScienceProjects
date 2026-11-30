/* Thin typed fetch layer. All endpoints are same-origin (/api) – Vite proxies in dev, FastAPI serves in prod. */
import { useCallback, useEffect, useState } from "react";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Any = any;

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function api<T = Any>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, body === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = j.detail ? (typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail)) : msg; } catch { /* ignore */ }
    throw new ApiError(r.status, msg);
  }
  return r.json();
}

export function useApi<T = Any>(path: string | null, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const load = useCallback(() => {
    if (!path) return;
    setLoading(true); setError(null);
    api<T>(path).then(setData).catch((e) => setError(String(e.message ?? e))).finally(() => setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, ...deps]);
  useEffect(load, [load]);
  return { data, error, loading, reload: load };
}

export const usd = (x: number | null | undefined, digits = 1) => {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  const a = Math.abs(x), sg = x < 0 ? "-" : "";
  if (a >= 1e9) return `${sg}$${(a / 1e9).toFixed(digits)}B`;
  if (a >= 1e6) return `${sg}$${(a / 1e6).toFixed(digits)}M`;
  if (a >= 1e3) return `${sg}$${(a / 1e3).toFixed(0)}K`;
  return `${sg}$${a.toFixed(0)}`;
};
export const pct = (x: number | null | undefined, d = 1) => {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  if (x > 0.995 && x < 1) return ">99%";        // calibrated probabilities are never shown as certainty
  if (x < 0.005 && x > 0) return "<1%";
  return `${(x * 100).toFixed(d)}%`;
};
export const num = (x: number | null | undefined, d = 2) => (x === null || x === undefined ? "–" : x.toFixed(d));
