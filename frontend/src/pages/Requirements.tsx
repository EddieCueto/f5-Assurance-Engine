import { useState } from "react";
import { api, post, useApi } from "../api";
import { href, Route } from "../route";
import { Card, Chip, Link, Loading } from "../ui";

const BIND_CLASS: Record<string, string> = { bound: "ok", applied: "ok", by_design: "info", manual: "warn", unresolved: "bad" };

export default function Requirements({ route }: { route: Route }) {
  const { data, error } = useApi("/assurance/requirements");
  if (!data) return <Loading error={error} />;
  const pols = [...new Map(data.requirements.map((q: any) => [q.policy.doc_id, q.policy])).values()] as any[];
  const counts: Record<string, number> = {};
  data.requirements.forEach((q: any) => { counts[q.status] = (counts[q.status] || 0) + 1; });
  return <>
    <Card title="Requirement catalogue">
      <p className="small muted">Every atomic requirement extracted from the policy in force, and how it is tested: <b>bound</b> (a check), <b>applied</b> (a condition used by a check),
        <b> by design</b> (the engine itself satisfies it), <b>manual</b> (no automated check), <b>unresolved</b> (a policy value the check needs is missing).</p>
      <p>{Object.entries(counts).map(([k, v]) => <span key={k}><span className={`chip ${BIND_CLASS[k] || ""}`}>{k}</span> {v} </span>)}</p>
      <table><thead><tr><th>id</th><th>modality</th><th>text</th><th>scope / values</th><th>tested by</th></tr></thead>
        <tbody>{data.requirements.map((q: any) => <tr key={q.id}>
          <td><code>{q.id}</code><div className="muted small">{q.source_ref?.split("#").pop()}</div></td><td className="small">{q.modality || q.kind}</td>
          <td className="small">{q.text}</td>
          <td className="small">{Object.entries(q.scope || {}).filter(([, v]) => v).map(([k, v]) => <div key={k}>{k}: {JSON.stringify(v)}</div>)}
            {(q.thresholds || []).map((t: any, i: number) => <div key={i} className="muted">{t.op} {t.value} {t.unit}</div>)}</td>
          <td className="small"><span className={`chip ${BIND_CLASS[q.status] || ""}`}>{q.status}</span>
            {(q.bindings || []).map((b: string) => <div key={b}><Link to="findings" q={{ binding: b, status: "all" }}>{b}</Link></div>)}
            {(q.cited_by || []).length > 0 && <div className="muted">cited by {q.cited_by.join(", ")}</div>}
            {(q.problems || []).map((p: string) => <div key={p} className="bad">{p}</div>)}</td></tr>)}</tbody></table>
    </Card>
    <Drafts policies={pols} route={route} />
  </>;
}

function Drafts({ policies, route }: { policies: any[]; route: Route }) {
  const pol = route.q.get("draft") || policies[0]?.doc_id || "";
  const [compare, setCompare] = useState(true);
  const [msg, setMsg] = useState("");
  const d = useApi(pol ? `/drafts/bindings/${encodeURIComponent(pol)}` : null, 5000, (b: any) => b.job?.state === "running");
  const body = d.res?.ok ? d.res.body : null;
  const start = async () => {
    setMsg("");
    const r = await post(`/drafts/bindings?policy=${encodeURIComponent(pol)}&compare=${compare}`);
    if (!r.ok) setMsg(r.body?.detail || "failed"); d.reload();
  };
  const review = async (id: string, decision: string) => { await post(`/drafts/bindings/${encodeURIComponent(pol)}/${encodeURIComponent(id)}/review`, { decision }); d.reload(); };
  const job = body?.job;
  return <>
    <Card title={<>Draft rule bindings <span className="chip">AI-drafted</span></>}>
      <p className="small muted">A local LLM drafts the <code>standards:</code> entry of <code>config/requirements.yaml</code> for a policy: one check template per requirement,
        fields from the data, values only as references to the policy text. Every binding is validated and dry-run (non-official). Accept the good ones and export them as YAML
        to review and commit; nothing is applied automatically.</p>
      <div className="row">
        <label>Policy<select value={pol} onChange={(e) => { window.location.hash = href("requirements", undefined, { draft: e.target.value }); }}>
          {policies.map((p) => <option key={p.doc_id} value={p.doc_id}>{p.doc_id} v{p.version}</option>)}</select></label>
        <label className="inline"><input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} /> compare with the hand-written bindings (leave-one-out)</label>
        <button className="primary" onClick={start} disabled={job?.state === "running"}>Draft</button>
        <a href={`/api/drafts/bindings/${encodeURIComponent(pol)}/export.yaml`} target="_blank" rel="noreferrer">export accepted (YAML)</a>
        {body?.bindings && <button onClick={async () => { if (confirm(`Discard the draft for ${pol}?`)) { await api(`/drafts/bindings/${encodeURIComponent(pol)}`, { method: "DELETE" }); d.reload(); } }}>discard draft</button>}
      </div>
      {msg && <p className="bad">{msg}</p>}
      {!d.res ? null : !d.res.ok ? <p className="muted">No draft yet for {pol}.</p> :
        job && job.state !== "done" ? <p>{job.state}: {job.progress} <span className="bad">{job.error}</span></p> :
        body?.bindings && <p className="small">Drafted {body.created_at} by {body.provenance.model} · {body.bindings.length} bindings, {body.manual.length} left manual ·
          {" "}{body.provenance.calls} LLM calls, {body.provenance.seconds}s · {body.bindings.filter((b: any) => b.review?.decision === "accept").length} accepted</p>}
    </Card>
    {body?.comparison && <Card title="Leave-one-out comparison with the hand-written bindings">
      <p>{Object.entries(body.comparison.rates).map(([k, v]: [string, any]) => <span key={k}>{k} <b>{v}</b> · </span>)}
        dry-run verdict agreement <b>{body.comparison.verdict_agreement}</b> ({body.comparison.verdicts_compared} pairs)</p>
      <table><thead><tr><th>requirement</th><th>hand-written</th><th>drafted</th>{["template", "record_type", "fields", "units", "scope"].map((k) => <th key={k}>{k}</th>)}</tr></thead>
        <tbody>{body.comparison.rows.map((r: any, i: number) => <tr key={i}><td>{r.requirement}</td><td>{r.hand}</td><td>{r.drafted || "—"}</td>
          {["template", "record_type", "fields", "units", "scope"].map((k) => <td key={k} className={r[k] ? "ok" : "bad"}>{r[k] ? "✓" : "✗"}</td>)}</tr>)}</tbody></table>
    </Card>}
    {body?.standard && <Card title="Standard-level settings (drafted without the LLM; review before committing)"><pre>{JSON.stringify(body.standard, null, 2)}</pre></Card>}
    {(body?.bindings || []).map((b: any) => <Card key={b.binding.id} title={<>{b.binding.id}{" "}
      {b.validation?.ok ? <span className="chip ok">valid</span> : <span className="chip bad">check</span>}{" "}
      {b.review && <Chip s={b.review.decision} />} <span className="muted small">confidence {b.confidence}</span></>}>
      <p className="small"><i>“{b.text}”</i> <span className="muted">({b.requirement})</span></p>
      {b.rationale && <p className="small muted">{b.rationale}</p>}
      <pre>{JSON.stringify(b.binding, null, 2)}</pre>
      <p className="small">dry run: {Object.entries(b.dry_run?.counts || {}).map(([k, n]: [string, any]) => <span key={k}><Chip s={k} /> {n} </span>)}</p>
      {(b.validation?.problems || []).length > 0 && <ul className="warn small">{b.validation.problems.map((p: string) => <li key={p}>{p}</li>)}</ul>}
      <button onClick={() => review(b.binding.id, "accept")}>accept</button> <button onClick={() => review(b.binding.id, "reject")}>reject</button>
    </Card>)}
    {(body?.manual || []).length > 0 && <Card title="Left manual">{body.manual.map((m: any) =>
      <p key={m.requirement} className="small"><b>{m.requirement}</b> {m.text} — <span className="muted">{m.reason}</span></p>)}</Card>}
  </>;
}
