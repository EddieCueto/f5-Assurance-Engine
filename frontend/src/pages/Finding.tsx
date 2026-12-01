import { useApi } from "../api";
import { Card, Chip, Link, Loading, Sev } from "../ui";

export default function Finding({ id }: { id: string }) {
  const { data, error } = useApi(`/assurance/findings/${encodeURIComponent(id)}`);
  if (!data) return <Loading error={error} />;
  const v = data.finding;
  const q = v.requirement;
  return <>
    <p><a href="javascript:history.back()">← back</a></p>
    <Card title={<>{v.binding} · {v.entity} {v.entity_name && <span className="muted">({v.entity_name})</span>} <Chip s={v.status} />
      {v.underlying_status && <span className="muted small"> underlying: {v.underlying_status.replace(/_/g, " ")}</span>} <Sev s={v.severity} basis={v.severity_basis} /></>}>
      <p className="big">{v.explanation}</p>
      {v.severity && <p className="small muted">Severity {v.severity}: {v.severity_basis} (rule in config/requirements.yaml → severity)</p>}
      <p><b>Requirement {q?.id}:</b> “{q ? q.text : "not found in the policy in force"}” <span className="muted small">{q?.source_ref}</span></p>
      {(v.cites || []).length > 0 && <div><div className="label">Conditions applied</div>
        <ul>{v.cites.map((c: any) => <li key={c.id}>{c.id}: “{c.text}”</li>)}</ul></div>}
      {v.interpretation && <p className="warn">Interpretation: {v.interpretation}</p>}
      {Object.keys(v.params || {}).length > 0 && <div><div className="label">Policy values used</div>
        <table><thead><tr><th>parameter</th><th>value</th><th>from the policy</th></tr></thead><tbody>
          {Object.entries(v.params).map(([k, p]: [string, any]) => <tr key={k}><td><code>{k}</code></td><td>{p.op} {String(p.value)} {p.unit}</td>
            <td className="small">“{p.source?.text}” <span className="muted">({p.source?.policy}, {p.source?.source_ref})</span></td></tr>)}</tbody></table></div>}
      <div className="label">Reasons</div>
      <ul>{v.reasons.map((r: string, i: number) => <li key={i}>{r}</li>)}</ul>
      {v.exception && <p className="info">Exception <b>{v.exception.id}</b> applied: approved by {v.exception.approved_by}, expires {v.exception.expires_on} <span className="muted small">({v.exception.source_ref})</span></p>}
      {(v.exceptions_rejected || []).map((x: any) => <p key={x.id} className="warn">Exception {x.id} not applied: {x.problems.join("; ")} <span className="muted small">({x.source_ref})</span></p>)}
    </Card>
    <Card title={`Evidence (${v.evidence.length})`}>
      {v.evidence.length === 0 ? <p className="muted">None.</p> : v.evidence.map((e: any, i: number) => <details key={i}>
        <summary><code>{e.source_ref}</code> {e.note && <span className="chip">{e.note}</span>} <span className="muted small">{JSON.stringify(e.values)}</span></summary>
        {e.document ? <>
          <p>{e.document.text}</p>
          {(e.document.dq_flags || []).length > 0 && <p className="small">{e.document.dq_flags.map((f: any, j: number) =>
            <span key={j} className={`chip ${f.severity === "warn" ? "warn" : ""}`} title={f.detail}>{f.code}{f.field ? `: ${f.field}` : ""}</span>)}</p>}
          <div className="grid2"><div><div className="label">raw values</div><pre>{JSON.stringify(e.document.raw, null, 2)}</pre></div>
            <div><div className="label">normalized fields</div><pre>{JSON.stringify(e.document.fields, null, 2)}</pre></div></div>
        </> : <p className="muted">document not found</p>}
      </details>)}
    </Card>
    <p className="small muted">Assessment {data.assessment_id} · inputs {data.assessment.inputs_sha256.slice(0, 16)}… · verdicts {data.assessment.verdicts_sha256.slice(0, 16)}… ·{" "}
      <Link to="findings" q={{ entity: v.entity, status: "all" }}>all verdicts for {v.entity}</Link></p>
  </>;
}
