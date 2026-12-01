import { useState } from "react";
import { post, useApi } from "../api";
import { href, Route } from "../route";
import { Card, Chip, Loading, Marked } from "../ui";

function Review({ s, onDone }: { s: any; onDone: () => void }) {
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  if (s.review) return <span><Chip s={s.review.decision} /> <span className="muted small">{s.review.note}</span></span>;
  if (!s.clause) return null;
  const go = async (decision: string) => {
    setBusy(true);
    await post(`/llm/suggestions/${encodeURIComponent(s.id)}/review`, { decision, note: note || null });
    setBusy(false); onDone();
  };
  return <div className="review">
    <input placeholder="note (optional)" value={note} onChange={(e) => setNote(e.target.value)} size={14} />
    <button disabled={busy} onClick={() => go("accept")}>accept</button> <button disabled={busy} onClick={() => go("reject")}>reject</button>
  </div>;
}

export function SuggestionRow({ s, onDone }: { s: any; onDone: () => void }) {
  const l = s.llm || {}, c = s.checks || {};
  return <tr>
    <td><b>{s.incident}</b><div className="muted small">{s.entity}</div></td>
    <td className="small"><Marked text={s.text} quote={l.incident_quote} />
      {l.weakness && <div className="muted">→ {l.weakness}</div>}
      {s.clause && l.clause_quote && <div>clause: <i>“{l.clause_quote}”</i></div>}
      {(c.problems || []).length > 0 && <div className="warn">{c.problems.join("; ")}</div>}</td>
    <td>{s.clause || "—"}<div><Chip s={s.state} />{s.weakness_candidate && <span className="chip bad">weakness</span>}</div></td>
    <td className="small">{(s.candidates || []).map((x: any, i: number) => <div key={x.clause}>#{i + 1} {x.clause} <span className="muted">sim {x.similarity.toFixed(2)} · nli {x.nli.toFixed(2)}</span></div>)}</td>
    <td>{(s.rule_verdicts || []).map((v: any) => <a key={v.id} href={href("finding", v.id)}><Chip s={v.status} /></a>)}</td>
    <td><Review s={s} onDone={onDone} /></td>
  </tr>;
}

const HEAD = <thead><tr><th>incident</th><th>description (quote highlighted)</th><th>clause</th><th>candidates</th><th>rule verdict</th><th>review</th></tr></thead>;

export default function Incidents({ route }: { route: Route }) {
  const state = route.q.get("state") || "";
  const clause = route.q.get("clause") || "";
  const status = useApi("/llm/status", 8000, (b: any) => b.state === "running");
  const sug = useApi(`/llm/suggestions?limit=500${state ? `&state=${state}` : ""}${clause ? `&clause=${encodeURIComponent(clause)}` : ""}`);
  const weak = useApi("/assurance/weaknesses");
  const st = status.data;
  const reload = () => { sug.reload(); weak.reload(); };
  return <>
    <Card title={<>Incidents linked to policy clauses <span className="chip">AI-suggested</span></>}>
      <p className="small muted">A local LLM proposes which clause each incident is evidence against. A link is <b>corroborated</b> only when both
        quotes appear word for word in their sources and an independent check agrees ({st?.agreement || "retrieval"}). Suggestions never change a verdict;
        accepted ones appear on the Posture page.</p>
      {st ? <p>{st.state} · {st.mode} · {st.done ?? 0}/{st.total ?? 0} incidents{st.seconds_per_incident ? ` · ${st.seconds_per_incident}s each` : ""} · <span className="muted small">{st.model || "LLM disabled"}</span>
        {st.state === "running" && <progress max={st.total} value={st.done} />} {st.error && <span className="bad">{st.error}</span>}</p> : <Loading />}
      <button onClick={async () => { await post("/llm/classify"); status.reload(); reload(); }}>Classify again</button>
      {st?.state === "running" && <button onClick={reload}>Refresh results</button>}
    </Card>
    <Card title="Control weakness candidates">
      <p className="small muted">Corroborated links where the rules say the service is compliant (or the risk is accepted): the control passed on paper but failed in practice.</p>
      {!weak.data ? <Loading error={weak.error} /> : weak.data.weaknesses.length === 0 ? <p className="muted">None so far.</p> :
        <table>{HEAD}<tbody>{weak.data.weaknesses.map((s: any) => <SuggestionRow key={s.id} s={{ ...s, state: "corroborated", weakness_candidate: true }} onDone={reload} />)}</tbody></table>}
    </Card>
    <Card title="Suggestions">
      <form className="row" key={route.q.toString()} onSubmit={(e) => { e.preventDefault(); const f = new FormData(e.currentTarget);
        window.location.hash = href("incidents", undefined, { state: String(f.get("state") || ""), clause: String(f.get("clause") || "").trim() }); }}>
        <label>State<select name="state" defaultValue={state}><option value="">all</option>
          {["corroborated", "needs_review", "unverified", "none", "nli_only"].map((s) => <option key={s}>{s}</option>)}</select></label>
        <label>Clause<input name="clause" defaultValue={clause} placeholder="RS-6" size={6} /></label>
        <button className="primary" type="submit">Show</button>
      </form>
      {!sug.data ? <Loading error={sug.error} /> : <>
        <p className="small">{sug.data.total} shown · {Object.entries(sug.data.counts).map(([k, v]: [string, any]) => <span key={k}><Chip s={k} /> {v} </span>)}</p>
        {sug.data.suggestions.length > 0 && <table>{HEAD}<tbody>{sug.data.suggestions.map((s: any) => <SuggestionRow key={s.id} s={s} onDone={reload} />)}</tbody></table>}
      </>}
    </Card>
  </>;
}
