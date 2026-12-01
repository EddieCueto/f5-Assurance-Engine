import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { diffFailing } from "../pages/Assessments";
import { href, parse } from "../route";
import { Marked } from "../ui";

const POSTURE = {
  assessment_id: "A-1", as_of: "2026-11-30", policies: [{ doc_id: "ORS-STD-001", version: "2.1" }],
  counts: { non_compliant: 2, compliant: 5 }, entities: 3, entities_failing: 1,
  by_tier: { T1: { entities: 2, failing: 1 }, T2: { entities: 1, failing: 0 } },
  by_requirement: [{ binding: "RS-6.certificates", text: "TLS certificates must…", status: "non_compliant", counts: { non_compliant: 2, compliant: 1 } }],
  by_severity: { high: 2 },
  by_entity: [{ entity: "SVC-001", name: "api-edge", tier: "T1", status: "non_compliant", would_fail_audit: true,
    failing: [{ binding: "RS-6.certificates", status: "non_compliant", reason: "certificate expires in 3 days", severity: "high",
      explanation: "A TLS certificate on api-edge (SVC-001) expires in 3 days; the standard requires more than 30 days of remaining validity." }] }],
  incident_links: { job: { state: "done", done: 1, total: 1 }, awaiting_review: 4, by_clause: { "RS-6": 1 },
    by_entity: { "SVC-001": [{ incident: "INC-7", clause: "RS-6", id: "x" }] },
    accepted: [{ id: "x", incident: "INC-7", entity: "SVC-001", clause: "RS-6", text: "cert expired", state: "corroborated",
      weakness: "renewal missed", rule_statuses: ["compliant"], weakness_candidate: true, review: { decision: "accept", note: "confirmed in RCA" } }] },
};
const MATRIX = { bindings: ["RS-6.certificates"], rows: [{ entity: "SVC-001", tier: "T1", cells: { "RS-6.certificates": { status: "non_compliant", id: "RS-6.certificates|SVC-001" } } }] };

function mockFetch(routes: Record<string, any>) {
  const calls: { url: string; init?: RequestInit }[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    const key = Object.keys(routes).find((k) => url.startsWith("/api" + k));
    const body = key ? routes[key] : { detail: "not found" };
    return { ok: !!key, status: key ? 200 : 404, text: async () => JSON.stringify(body) } as any;
  }));
  return calls;
}

beforeEach(() => { window.location.hash = ""; });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe("routing", () => {
  it("parses and builds hash routes", () => {
    const r = parse("#/finding/RS-6.certificates%7CSVC-001?x=1");
    expect(r.page).toBe("finding");
    expect(r.arg).toBe("RS-6.certificates|SVC-001");
    expect(r.q.get("x")).toBe("1");
    expect(href("findings", undefined, { entity: "SVC-1", tier: "" })).toBe("#/findings?entity=SVC-1");
    expect(parse("").page).toBe("posture");
  });
});

describe("posture page", () => {
  it("shows counts, failing services, accepted incident links and the matrix", async () => {
    mockFetch({ "/assurance/posture": POSTURE, "/assurance/matrix": MATRIX, "/health": { status: "ok" } });
    render(<App />);
    expect((await screen.findAllByText(/would fail an audit today/)).length).toBe(2);
    expect(screen.getByText("A-1")).toBeTruthy();
    expect(screen.getAllByText("INC-7").length).toBeGreaterThan(0);          // accepted link (table + service row)
    expect(screen.getByText("confirmed in RCA")).toBeTruthy();
    expect(screen.getByText("control weakness")).toBeTruthy();
    expect(screen.getByText(/expires in 3 days; the standard requires/)).toBeTruthy();           // plain-English explanation
    expect(screen.getAllByText("finding").length).toBeGreaterThan(0);                            // brief's status vocabulary
    expect(screen.getByText(/4 suggestion\(s\) awaiting review/)).toBeTruthy();
    await waitFor(() => expect(document.querySelector('table.matrix a[href="#/finding/RS-6.certificates%7CSVC-001"]')).toBeTruthy());
  });
});

describe("incidents page", () => {
  it("posts a review with the note", async () => {
    window.location.hash = "#/incidents";
    const s = { id: "incidents.csv#row=3", incident: "INC-7", entity: "SVC-001", text: "TLS cert expired on api-edge", clause: "RS-6",
      state: "corroborated", weakness_candidate: false, candidates: [{ clause: "RS-6", similarity: 0.7, nli: 0.2 }],
      llm: { incident_quote: "TLS cert expired", clause_quote: "renewed", weakness: "renewal missed" }, checks: {}, rule_verdicts: [], review: null };
    const calls = mockFetch({ "/llm/status": { state: "done", done: 1, total: 1, mode: "llm+retrieval" }, "/llm/suggestions": { total: 1, counts: { corroborated: 1 }, suggestions: [s] },
      "/assurance/weaknesses": { weaknesses: [] }, "/health": { status: "ok" } });
    render(<App />);
    await screen.findByText("TLS cert expired");                                  // highlighted quote
    fireEvent.change(screen.getByPlaceholderText("note (optional)"), { target: { value: "matches RCA" } });
    fireEvent.click(screen.getByText("accept"));
    await waitFor(() => expect(calls.some((c) => c.url.includes("/review") && c.init?.method === "POST")).toBe(true));
    const c = calls.find((c) => c.url.includes("/review"))!;
    expect(c.url).toBe("/api/llm/suggestions/incidents.csv%23row%3D3/review");
    expect(JSON.parse(String(c.init!.body))).toEqual({ decision: "accept", note: "matches RCA" });
  });
});

describe("helpers", () => {
  it("highlights a quote case-insensitively", () => {
    const { container } = render(<p><Marked text="Backup job FAILED silently" quote="job failed" /></p>);
    expect(container.querySelector("mark")!.textContent).toBe("job FAILED");
  });
  it("diffs failing verdicts between assessments", () => {
    const v = (id: string, status: string) => ({ id, status, binding: id.split("|")[0], entity: id.split("|")[1], reasons: [""] });
    const d = diffFailing({ verdicts: [v("a|1", "non_compliant"), v("b|1", "observation"), v("c|1", "compliant")] },
                          { verdicts: [v("a|1", "insufficient_evidence"), v("c|1", "non_compliant")] });
    expect(d.added.map((x) => x.id)).toEqual(["c|1"]);
    expect(d.resolved.map((x) => x.id)).toEqual(["b|1"]);
    expect(d.changed.map((x) => [x.id, x.before, x.status])).toEqual([["a|1", "non_compliant", "insufficient_evidence"]]);
  });
});

describe("outlook page", () => {
  it("separates certain scheduled breaches from telemetry probabilities and shows the backtest caveat", async () => {
    window.location.hash = "#/outlook";
    const F = {
      as_of: "2026-11-01", weeks: 8, finding_run: 2, report_min_probability: 0.1,
      scheduled: [{ id: "RS-6.certificates|SVC-016", binding: "RS-6.certificates", entity: "SVC-016", entity_name: "case-mgmt", tier: "T2",
        by: "2026-12-06", severity: "medium", explanation: "A TLS certificate on case-mgmt (SVC-016) expires in 29 days" }],
      telemetry: [{ id: "RS-9.controls[CT-REP-02]|SVC-002", entity: "SVC-002", control: "CT-REP-02", now: "compliant", probability: 0.42,
        driver: "trend", interval: null, threshold: { phrase: "≤ 60 seconds" },
        trend: { watch: true, slope_per_week: 1.5, projected_end_80: [50.3, 60.1] }, why: "0 breach week(s) in 26 observed" }],
      backtest: { fit_until: "2026-09-06", scored_weeks: 8, series_scored: 126, events: 1, brier: 0.01, brier_baseline: 0.008,
        skill_vs_baseline: -0.2, underpowered: true, calibration: [] },
    };
    mockFetch({ "/assurance/forecast": F, "/health": { status: "ok" } });
    render(<App />);
    expect(await screen.findByText(/expires in 29 days/)).toBeTruthy();
    expect(screen.getByText("42%")).toBeTruthy();
    expect(screen.getByText("watch")).toBeTruthy();
    expect(screen.getByText(/Too few real findings/)).toBeTruthy();
  });
});
