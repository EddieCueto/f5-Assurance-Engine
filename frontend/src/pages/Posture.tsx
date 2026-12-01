import { useApi } from "../api";
import { Card, Chip, Counts, Link, Loading, Sev, SEVERITIES, STATUSES } from "../ui";

export default function Posture() {
  const { data: p, error } = useApi("/assurance/posture");
  const { data: m } = useApi("/assurance/matrix");
  if (!p) return <Loading error={error} />;
  const pol = (p.policies || []).map((x: any) => `${x.doc_id} v${x.version}`).join(", ");
  const il = p.incident_links || { accepted: [], by_entity: {}, by_clause: {}, awaiting_review: 0, job: {} };
  const failing = p.by_entity.filter((e: any) => e.would_fail_audit);
  return <>
    <Card title="Compliance posture">
      <p>Assessment <b>{p.assessment_id}</b> · as of {p.as_of} · policy {pol} ·{" "}
        <a href={`/api/assurance/assessments/${encodeURIComponent(p.assessment_id)}`} target="_blank" rel="noreferrer">assessment record (JSON)</a></p>
      <p><Counts counts={p.counts} /></p>
      <p>Open findings by severity: {SEVERITIES.filter((s) => p.by_severity?.[s]).map((s) =>
        <span key={s}><Link to="findings" q={{ severity: s }}><Sev s={s} /></Link> {p.by_severity[s]} </span>)}</p>
      <p className="big"><b>{p.entities_failing}</b> of {p.entities} services would fail an audit today</p>
      <table className="narrow"><thead><tr><th>tier</th><th className="num">failing</th><th className="num">services</th></tr></thead>
        <tbody>{Object.entries(p.by_tier).map(([t, v]: [string, any]) =>
          <tr key={t}><td>{t}</td><td className="num">{v.failing}</td><td className="num">{v.entities}</td></tr>)}</tbody></table>
    </Card>

    <Card title="Requirements">
      <table><thead><tr><th>binding</th><th>requirement</th><th>status</th>{STATUSES.map((s) => <th key={s} className="num"><Chip s={s} short /></th>)}</tr></thead>
        <tbody>{p.by_requirement.map((r: any) => <tr key={r.binding}>
          <td><Link to="findings" q={{ binding: r.binding, status: "all" }}>{r.binding}</Link></td>
          <td className="small muted">{(r.text || "").slice(0, 120)}</td><td><Chip s={r.status} /></td>
          {STATUSES.map((s) => <td key={s} className="num">{r.counts[s] || ""}</td>)}</tr>)}</tbody></table>
    </Card>

    <Card title="Services that would fail an audit today">
      {failing.length ? <table><thead><tr><th>service</th><th>tier</th><th>status</th><th>failing requirements</th><th>incident links</th></tr></thead>
        <tbody>{failing.map((e: any) => <tr key={e.entity}>
          <td><Link to="findings" q={{ entity: e.entity, status: "all" }}>{e.entity}</Link> <span className="muted">{e.name}</span></td>
          <td>{e.tier || "unregistered"}</td><td><Chip s={e.status} /></td>
          <td className="small">{e.failing.map((f: any) => <div key={f.binding}><Sev s={f.severity} /> <Link to="finding" arg={`${f.binding}|${e.entity}`}>{f.binding}</Link>: {f.explanation || f.reason}</div>)}</td>
          <td className="small">{(il.by_entity[e.entity] || []).map((x: any) => <div key={x.id}>{x.incident} → {x.clause}</div>)}</td>
        </tr>)}</tbody></table> : <p>None.</p>}
    </Card>

    <Card title={<>Accepted incident links <span className="chip">AI-suggested, human-accepted</span></>}>
      <p className="small muted">Incidents an analyst confirmed as evidence against a clause. Annotations only: they never change a verdict or the counts above.</p>
      {il.accepted.length ? <table><thead><tr><th>incident</th><th>service</th><th>clause</th><th>rule verdict</th><th>weakness</th><th>note</th></tr></thead>
        <tbody>{il.accepted.map((x: any) => <tr key={x.id}>
          <td>{x.incident}</td><td><Link to="findings" q={{ entity: x.entity, status: "all" }}>{x.entity}</Link></td><td>{x.clause}</td>
          <td>{x.rule_statuses.map((s: string) => <Chip key={s} s={s} />)}</td>
          <td className="small">{x.weakness_candidate && <span className="chip bad">control weakness</span>} {x.weakness}</td>
          <td className="small muted">{x.review?.note}</td></tr>)}</tbody></table> : <p className="muted">No accepted links yet.</p>}
      <p className="small muted">{il.awaiting_review} suggestion(s) awaiting review — <Link to="incidents">review them</Link> · classification {il.job.state} {il.job.done ?? 0}/{il.job.total ?? 0}</p>
    </Card>

    <Card title="Service × requirement">
      {!m ? <Loading /> : <div className="scroll"><table className="matrix"><thead><tr><th>service</th><th>tier</th>
        {m.bindings.map((b: string) => <th key={b} className="rot"><span>{b}</span></th>)}</tr></thead>
        <tbody>{m.rows.map((r: any) => <tr key={r.entity}><td title={r.name}>{r.entity}</td><td>{r.tier || "—"}</td>
          {m.bindings.map((b: string) => { const c = r.cells[b];
            return <td key={b} className="cell">{c ? <a href={`#/finding/${encodeURIComponent(c.id)}`}><Chip s={c.status} short title={`${b} · ${c.status}`} /></a> : ""}</td>; })}
        </tr>)}</tbody></table></div>}
      <p className="small muted">F finding · U unable to assess · O observation · E excepted · C compliant · – not applicable</p>
    </Card>
  </>;
}
