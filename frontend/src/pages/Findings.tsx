import { useApi } from "../api";
import { href, Route } from "../route";
import { Card, Chip, LABEL, Link, Loading, Sev, SEVERITIES, STATUSES } from "../ui";

const FIELDS = ["status", "severity", "tier", "clause", "binding", "entity"] as const;

export default function Findings({ route }: { route: Route }) {
  const q = route.q;
  const params = new URLSearchParams();
  for (const k of FIELDS) {
    const v = q.get(k);
    if (v && !(k === "status" && v === "all")) params.set(k, v);
  }
  if (q.get("status") === "all") params.set("status", STATUSES.join(","));
  const { data, error } = useApi(`/assurance/findings?${params}`);
  const submit = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    window.location.hash = href("findings", undefined, Object.fromEntries(FIELDS.map((k) => [k, String(f.get(k) || "").trim()])));
  };
  return <>
    <Card title="Findings">
      <form className="row" onSubmit={submit} key={route.q.toString()}>
        <label>Status<select name="status" defaultValue={q.get("status") || ""}>
          <option value="">all except compliant / not applicable</option><option value="all">everything</option>
          {STATUSES.map((s) => <option key={s} value={s}>{LABEL[s]}</option>)}</select></label>
        <label>Severity<select name="severity" defaultValue={q.get("severity") || ""}><option value="">any</option>
          {SEVERITIES.map((s) => <option key={s}>{s}</option>)}</select></label>
        <label>Tier<select name="tier" defaultValue={q.get("tier") || ""}><option value="">any</option><option>T1</option><option>T2</option><option>T3</option></select></label>
        <label>Clause<input name="clause" defaultValue={q.get("clause") || ""} placeholder="RS-3" size={6} /></label>
        <label>Requirement<input name="binding" defaultValue={q.get("binding") || ""} placeholder="RS-3.dr_tier1" size={16} /></label>
        <label>Service<input name="entity" defaultValue={q.get("entity") || ""} placeholder="SVC-007" size={9} /></label>
        <button className="primary" type="submit">Show</button>
        <a href="#/findings">clear</a>
      </form>
    </Card>
    <Card title={data ? `${data.total} verdict(s), most severe first (as of ${data.as_of})` : "…"}>
      {!data ? <Loading error={error} /> : data.findings.length === 0 ? <p>No findings.</p> :
        <table><thead><tr><th>severity</th><th>status</th><th>requirement</th><th>service</th><th>tier</th><th>explanation</th><th className="num">evidence</th></tr></thead>
          <tbody>{data.findings.map((v: any) => <tr key={v.id}>
            <td><Sev s={v.severity} basis={v.severity_basis} /></td>
            <td><Chip s={v.status} /></td><td><Link to="finding" arg={v.id}>{v.binding}</Link></td>
            <td>{v.entity} <span className="muted small">{v.entity_name}</span></td><td>{v.entity_tier || ""}</td>
            <td className="small"><p className="explain">{v.explanation}</p><span className="muted">{v.reason}</span>
              {v.exception && <span className="chip info">{v.exception}</span>}</td><td className="num">{v.evidence_count}</td></tr>)}</tbody></table>}
    </Card>
  </>;
}
