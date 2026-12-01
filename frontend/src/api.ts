import { useCallback, useEffect, useState } from "react";

export type Res<T = any> = { ok: boolean; status: number; body: T };

export async function api<T = any>(path: string, opts: RequestInit = {}): Promise<Res<T>> {
  const r = await fetch("/api" + path, { headers: { "Content-Type": "application/json" }, ...opts });
  const text = await r.text();
  let body: any = text;
  try { body = JSON.parse(text); } catch { /* plain text (e.g. YAML export) */ }
  return { ok: r.ok, status: r.status, body };
}

export const post = (path: string, data?: unknown) =>
  api(path, { method: "POST", body: data === undefined ? undefined : JSON.stringify(data) });

/** Fetch on mount and whenever `path` changes; `reload()` refetches. `every` (ms) polls while `poll()` is true. */
export function useApi<T = any>(path: string | null, every?: number, poll?: (b: T) => boolean) {
  const [res, setRes] = useState<Res<T> | null>(null);
  const [n, setN] = useState(0);
  const reload = useCallback(() => setN((x) => x + 1), []);
  useEffect(() => {
    if (!path) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    api<T>(path).then((r) => {
      if (!alive) return;
      setRes(r);
      if (every && poll && r.ok && poll(r.body)) timer = setTimeout(() => setN((x) => x + 1), every);
    }).catch((e) => alive && setRes({ ok: false, status: 0, body: { detail: String(e) } as any }));
    return () => { alive = false; if (timer) clearTimeout(timer); };
  }, [path, n]);
  return { res, data: res?.ok ? res.body : null, error: res && !res.ok ? ((res.body as any)?.detail ?? `HTTP ${res.status}`) : null, reload };
}
