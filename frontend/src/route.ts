import { useEffect, useState } from "react";

/** Hash routing: #/page/arg?key=value - no router dependency, works behind any static server. */
export type Route = { page: string; arg: string; q: URLSearchParams };

export function parse(hash: string): Route {
  const h = hash.replace(/^#\/?/, "");
  const [path, qs = ""] = h.split("?");
  const [page, ...rest] = path.split("/");
  return { page: page || "posture", arg: decodeURIComponent(rest.join("/")), q: new URLSearchParams(qs) };
}

export function href(page: string, arg?: string, q?: Record<string, string | undefined>) {
  const qs = new URLSearchParams(Object.entries(q || {}).filter(([, v]) => v) as [string, string][]).toString();
  return `#/${page}${arg ? "/" + encodeURIComponent(arg) : ""}${qs ? "?" + qs : ""}`;
}

export function useRoute(): Route {
  const [r, setR] = useState(() => parse(window.location.hash));
  useEffect(() => {
    const on = () => setR(parse(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return r;
}
