import { useApi } from "../api";
import { Card, Chip, Link, Loading, Sev } from "../ui";

const pct = (p: number) => `${Math.round(p * 100)}%`;

/** Deep dive (Option 1): what will breach in the next N weeks if nothing changes. */
export default function Outlook() {
  const { data: f, error } = useApi("/assurance/forecast?weeks=8");
  if (!f) return <Loading error={error} />;
  const bt = f.backtest || {};
  const byWeek: Record<string, any[]> = {};
  for (const x of f.scheduled) (byWeek[x.by] ||= []).push(x);
  const services = new Set(f.scheduled.map((x: any) => x.entity));
  return <>
    <Card title={`Outlook: the next ${f.weeks} weeks from ${f.as_of}`}>
      <p className="big"><b>{f.scheduled.length}</b> more requirement checks on <b>{services.size}</b> services will fail by{" "}
        {f.scheduled.length ? f.scheduled[f.scheduled.length - 1].by : "—"} unless someone acts: DR tests, restore tests and
        certificates reaching the age or expiry the standard allows.</p>
      <p className="small muted">These are certain, not predicted: the same reviewed rules are re-run on each future date with
        today's data. Telemetry below is a probability, with its uncertainty and validation.</p>
    </Card>

    <Card title="Scheduled: certain unless someone acts">
      <table><thead><tr><th>fails by</th><th>severity</th><th>requirement</th><th>service</th><th>tier</th><th>what happens</th></tr></thead>
        <tbody>{Object.entries(byWeek).map(([wk, xs]) => xs.map((x: any, i: number) => <tr key={x.id}>
          <td>{i === 0 ? <b>{wk}</b> : ""}</td><td><Sev s={x.severity} /></td>
          <td><Link to="finding" arg={x.id}>{x.binding}</Link></td>
          <td>{x.entity} <span className="muted small">{x.entity_name}</span></td><td>{x.tier}</td>
          <td className="small">{x.explanation}</td></tr>))}</tbody></table>
    </Card>

    <Card title="Telemetry (RS-9): chance of a finding within the horizon">
      <p className="small muted">A finding needs {f.finding_run} consecutive weeks in breach. Two mechanisms, the larger is shown:
        <b> persistence</b> (how often this control breaches, and stays breached, on this and similar services) and
        <b> trend</b> (a slow drift towards the threshold). Shown when ≥ {pct(f.report_min_probability)} or when the
        trend's 80% band crosses the threshold (watch).</p>
      {f.telemetry.length === 0 ? <p>No control is likely to reach a finding.</p> :
        <table><thead><tr><th>service</th><th>control</th><th>now</th><th className="num">chance</th><th>driver</th>
          <th>uncertainty</th><th>basis</th></tr></thead>
          <tbody>{f.telemetry.map((x: any) => <tr key={x.id}>
            <td>{x.entity} <span className="muted small">{x.entity_name}</span></td>
            <td><Link to="finding" arg={x.id}>{x.control}</Link> <span className="muted small">{x.threshold?.phrase}</span></td>
            <td><Chip s={x.now} /></td><td className="num"><b>{pct(x.probability)}</b></td>
            <td>{x.driver}{x.trend?.watch && <span className="chip warn">watch</span>}</td>
            <td className="small">{x.driver === "persistence" && x.interval ? `80% interval ${pct(x.interval[0])}–${pct(x.interval[1])}`
              : x.trend ? `value in ${f.weeks} weeks: ${x.trend.projected_end_80[0]}–${x.trend.projected_end_80[1]} (80%), trend ${x.trend.slope_per_week}/week` : ""}</td>
            <td className="small muted">{x.why}</td></tr>)}</tbody></table>}
    </Card>

    <Card title="How far to trust the telemetry forecast (backtest)">
      {bt.note ? <p>{bt.note}</p> : <>
        <p>Fitted on data up to {bt.fit_until}, scored on the following {bt.scored_weeks} weeks: {bt.series_scored} series,{" "}
          <b>{bt.events}</b> real finding(s). Brier score {bt.brier} vs {bt.brier_baseline} for a base-rate baseline
          (skill {bt.skill_vs_baseline}).</p>
        {bt.underpowered && <p className="warn-text">Too few real findings in the history to validate the probabilities: treat them as a
          ranking for attention, not as calibrated odds. The scheduled list above does not depend on this.</p>}
        <table className="narrow"><thead><tr><th>predicted</th><th className="num">series</th><th className="num">mean predicted</th><th className="num">observed</th></tr></thead>
          <tbody>{(bt.calibration || []).map((c: any) => <tr key={c.predicted}><td>{c.predicted}</td><td className="num">{c.series}</td>
            <td className="num">{pct(c.mean_predicted)}</td><td className="num">{pct(c.observed)}</td></tr>)}</tbody></table>
      </>}
    </Card>
  </>;
}
