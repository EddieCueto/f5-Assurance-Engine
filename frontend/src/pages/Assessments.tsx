import { useEffect, useState } from "react";
import { api, useApi } from "../api";
import { Card, Chip, Counts, Link, Loading } from "../ui";

const FAILING = new Set(["non_compliant", "insufficient_evidence", "observation"]);

/** Failing verdicts that appear, disappear or change status between two assessment records. */
export function diffFailing(a: any, b: any) {
  const m = (r: any) => new Map<string, any>(r.verdicts.filter((v: any) => FAILING.has(v.status)).map((v: any) => [v.id, v]));
  const A = m(a), B = m(b);
  const added = [...B.values()].filter((v) => !A.has(v.id));
  const resolved = [...A.values()].filter((v) => !B.has(v.id));
  const changed = [...B.values()].filter((v) => A.has(v.id) && A.get(v.id).status !== v.status).map((v) => ({ ...v, before: A.get(v.id).status }));
  return { added, resolved, changed };
}

export default function Assessments() {
  const { data, error } = useApi("/assurance/assessments");
  const [pick, setPick] = useState<[string, string] | null>(null);
  const [diff, setDiff] = useState<any>(null);
  useEffect(() => {
    if (!pick) return;
    setDiff(null);
    Promise.all(pick.map((id) => api(`/assurance/assessments/${encodeURIComponent(id)}`))).then(([a, b]) =>
      setDiff(a.ok && b.ok ? diffFailing(a.body, b.body) : { error: "could not load both records" }));
  }, [pick?.[0], pick?.[1]]);
  if (!data) return <Loading error={error} />;
  const list = data.assessments;
  const choose = (e: React.FormEvent<HTMLFormElement>) => { e.preventDefault(); const f = new FormData(e.currentTarget); setPick([String(f.get("a")), String(f.get("b"))]); };
  return <>
    <Card title="Assessment history">
      <p className="small muted">Every evaluation writes an immutable record: the hashes of its inputs (data files, policy, bindings, code, models) and of its verdicts.
        Same inputs give the same verdicts hash.</p>
      <table><thead><tr><th>assessment</th><th>created</th><th>as of</th><th>inputs sha256</th><th>verdicts sha256</th><th>counts</th></tr></thead>
        <tbody>{list.map((x: any) => <tr key={x.assessment_id}>
          <td><a href={`/api/assurance/assessments/${encodeURIComponent(x.assessment_id)}`} target="_blank" rel="noreferrer">{x.assessment_id}</a>
            {x.assessment_id === data.current && <span className="chip ok">current</span>}</td>
          <td className="small">{x.created_at}</td><td>{x.as_of}</td><td><code>{x.inputs_sha256.slice(0, 12)}</code></td><td><code>{x.verdicts_sha256.slice(0, 12)}</code></td>
          <td className="small"><Counts counts={x.summary.counts} /></td></tr>)}</tbody></table>
    </Card>
    <Card title="Compare two assessments (failing verdicts)">
      {list.length < 2 ? <p className="muted">Only one assessment so far: change a file in data/ (or POST /evaluate) to create another.</p> :
        <form className="row" onSubmit={choose}>
          <label>Before<select name="a" defaultValue={list[1].assessment_id}>{list.map((x: any) => <option key={x.assessment_id}>{x.assessment_id}</option>)}</select></label>
          <label>After<select name="b" defaultValue={list[0].assessment_id}>{list.map((x: any) => <option key={x.assessment_id}>{x.assessment_id}</option>)}</select></label>
          <button className="primary" type="submit">Compare</button>
        </form>}
      {pick && !diff && <Loading />}
      {diff?.error && <p className="bad">{diff.error}</p>}
      {diff && !diff.error && <>
        <p><b>{diff.added.length}</b> new · <b>{diff.resolved.length}</b> resolved · <b>{diff.changed.length}</b> changed status</p>
        <table><thead><tr><th>change</th><th>requirement</th><th>service</th><th>status</th><th>reason</th></tr></thead><tbody>
          {diff.added.map((v: any) => <tr key={"a" + v.id}><td className="bad">new</td><td>{v.binding}</td><td>{v.entity}</td><td><Chip s={v.status} /></td><td className="small">{v.reasons[0]}</td></tr>)}
          {diff.changed.map((v: any) => <tr key={"c" + v.id}><td className="warn">changed</td><td>{v.binding}</td><td>{v.entity}</td><td><Chip s={v.before} /> → <Chip s={v.status} /></td><td className="small">{v.reasons[0]}</td></tr>)}
          {diff.resolved.map((v: any) => <tr key={"r" + v.id}><td className="ok">resolved</td><td>{v.binding}</td><td>{v.entity}</td><td><Chip s={v.status} /></td><td className="small">{v.reasons[0]}</td></tr>)}
        </tbody></table>
        <p className="small muted">Verdict ids are (requirement binding | service); details link to the <Link to="findings">current</Link> assessment only.</p>
      </>}
    </Card>
  </>;
}
