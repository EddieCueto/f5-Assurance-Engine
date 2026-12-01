import React from "react";
import { href } from "./route";

export const STATUSES = ["non_compliant", "insufficient_evidence", "observation", "accepted_risk", "compliant", "not_applicable"];
const CLASS: Record<string, string> = {
  non_compliant: "bad", insufficient_evidence: "warn", observation: "warn", accepted_risk: "info", compliant: "ok", not_applicable: "",
  corroborated: "ok", needs_review: "warn", unverified: "bad", none: "", nli_only: "warn", accept: "ok", reject: "bad",
};
const SHORT: Record<string, string> = {
  non_compliant: "F", insufficient_evidence: "U", observation: "O", accepted_risk: "E", compliant: "C", not_applicable: "–",
};
/** The brief's vocabulary: finding / observation / excepted / unable to assess (API values stay as they are). */
export const LABEL: Record<string, string> = {
  non_compliant: "finding", insufficient_evidence: "unable to assess", observation: "observation", accepted_risk: "excepted",
  compliant: "compliant", not_applicable: "not applicable",
};
export const SEVERITIES = ["critical", "high", "medium", "low"];

export function Sev({ s, basis }: { s?: string | null; basis?: string | null }) {
  return s ? <span className={`chip sev-${s}`} title={basis ? `severity: ${basis}` : undefined}>{s}</span> : <span className="muted">—</span>;
}

export function Chip({ s, short, title }: { s: string; short?: boolean; title?: string }) {
  return <span className={`chip ${CLASS[s] ?? ""}`} title={title ?? LABEL[s] ?? s}>{short ? SHORT[s] ?? s : LABEL[s] ?? s.replace(/_/g, " ")}</span>;
}

export function Card({ title, children, extra }: { title?: React.ReactNode; children: React.ReactNode; extra?: React.ReactNode }) {
  return <section className="card">{title && <h2>{title}{extra && <span className="extra">{extra}</span>}</h2>}{children}</section>;
}

export function Loading({ error }: { error?: string | null }) {
  return error ? <p className="bad">{error}</p> : <p className="muted">Loading…</p>;
}

export const Link = ({ to, arg, q, children }: { to: string; arg?: string; q?: Record<string, string | undefined>; children: React.ReactNode }) =>
  <a href={href(to, arg, q)}>{children}</a>;

/** Highlight `quote` inside `text` (case-insensitive, first occurrence). */
export function Marked({ text, quote }: { text: string; quote?: string }) {
  const q = (quote || "").trim();
  const i = q ? text.toLowerCase().indexOf(q.toLowerCase()) : -1;
  if (i < 0) return <>{text}</>;
  return <>{text.slice(0, i)}<mark>{text.slice(i, i + q.length)}</mark>{text.slice(i + q.length)}</>;
}

export function Counts({ counts }: { counts: Record<string, number> }) {
  return <span className="counts">{STATUSES.filter((s) => counts[s]).map((s) => <span key={s}><Chip s={s} /> {counts[s]}</span>)}</span>;
}
