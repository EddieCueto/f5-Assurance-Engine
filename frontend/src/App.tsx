import { useApi } from "./api";
import { useRoute } from "./route";
import Assessments from "./pages/Assessments";
import Finding from "./pages/Finding";
import Findings from "./pages/Findings";
import Incidents from "./pages/Incidents";
import Outlook from "./pages/Outlook";
import Posture from "./pages/Posture";
import Requirements from "./pages/Requirements";

const NAV: [string, string][] = [["posture", "Posture"], ["findings", "Findings"], ["outlook", "Outlook (8 weeks)"], ["incidents", "Incidents → clauses"],
  ["requirements", "Requirements"], ["assessments", "Assessments"]];

function Health() {
  const { data, error } = useApi("/health", 10000, () => true);
  const s = data?.status ?? (error ? "unreachable" : "…");
  const cls = s === "ok" ? "ok" : s === "unreachable" ? "bad" : "busy";
  return <span className="health" title={data?.assessment?.assessment_id}><span className={`dot ${cls}`} /> engine {s}
    {data?.llm?.state === "running" && <> · classifying {data.llm.done}/{data.llm.total}</>}</span>;
}

export default function App() {
  const route = useRoute();
  const page = route.page === "finding" ? "findings" : route.page;
  return <>
    <header>
      <h1>Assurance</h1>
      <nav>{NAV.map(([k, label]) => <a key={k} href={`#/${k}`} className={page === k ? "active" : ""}>{label}</a>)}
        <a href="/explorer/" title="search, data quality, model review">Explorer ↗</a></nav>
      <Health />
    </header>
    <main>
      {route.page === "posture" && <Posture />}
      {route.page === "findings" && <Findings route={route} />}
      {route.page === "finding" && <Finding id={route.arg} key={route.arg} />}
      {route.page === "outlook" && <Outlook />}
      {route.page === "incidents" && <Incidents route={route} />}
      {route.page === "requirements" && <Requirements route={route} />}
      {route.page === "assessments" && <Assessments />}
      {!NAV.some(([k]) => k === route.page) && route.page !== "finding" && <p>Unknown page. <a href="#/posture">Go to posture</a></p>}
    </main>
  </>;
}
