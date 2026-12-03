import { useEffect, useState } from "react";
import { api, pct } from "../api";
import { Curves, Fig, GroupBars, HBars, PageHead, ScatterPlot, heat } from "../components";

const POL = ["fixed", "random", "ucb", "linucb"];
const short = (m: string) => m.replace(/-mnli$/, "").replace(/^synthetic-/, "syn·");

/** One-line question and one-line takeaway above each study. */
function Context({ q, take }: { q: string; take: React.ReactNode }) {
  return (
    <div className="context">
      <div><span className="k">Question</span><p>{q}</p></div>
      <div className="take"><span className="k">Answer</span><p>{take}</p></div>
    </div>
  );
}

export default function Studies() {
  const [s, setS] = useState<Record<string, any> | null>(null);
  useEffect(() => { api.studies().then(setS); }, []);
  if (!s) return <p className="muted">Loading…</p>;
  if (!Object.keys(s).length) return <div className="panel">No study results yet. Run <code>python -m research.cli study</code>.</div>;
  const rq1 = Object.entries(s).filter(([k]) => k.startsWith("rq1_"));
  const rq3 = Object.entries(s).filter(([k]) => k.startsWith("rq3_"));
  const abl = Object.entries(s).filter(([k]) => k.startsWith("ablations_"));
  return (
    <div className="reveal">
      <PageHead eyebrow="Research findings" title="What the edits reveal"
        aside="1000 sentence pairs, 10 seeds, 9 models. Each section asks one question." />
      {s.baseline_accuracy && <Baseline b={s.baseline_accuracy} />}
      {rq1.map(([k, v]) => <RQ1 key={k} r={v} />)}
      {abl.map(([k, v]) => <Ablation key={k} r={v} />)}
      {s.rq2_attribution && <RQ2 r={s.rq2_attribution} />}
      {rq3.map(([k, v]) => <RQ3 key={k} r={v} />)}
    </div>
  );
}

function Baseline({ b }: { b: any }) {
  const cols = ["lexical_overlap", "subsequence", "constituent"];
  const models = Object.keys(b[Object.keys(b)[0]]);
  const data = models.filter(m => !m.startsWith("synthetic")).map(m => ({
    name: m, "MNLI accuracy": b.mnli?.[m]?.accuracy, "HANS non-entailment (mean)": cols.reduce((a, c) => a + (b.hans?.[m]?.[`${c}/non_entailment`] ?? 0), 0) / cols.length,
    "ANLI R1": b.anli_r1?.[m]?.accuracy,
  }));
  return (
    <div className="panel">
      <h3>Standard benchmark evaluation</h3>
      <Context q="Does a high score mean real understanding?"
        take="No. Models score 60–83% on MNLI but near 0% on HANS word-overlap traps." />
      <div className="grid g-wide">
        <div>
          <GroupBars data={data} keys={["MNLI accuracy", "HANS non-entailment (mean)", "ANLI R1"]} percent domain={[0, 1]} />
          <Fig n="4">First bar = normal score. Second bar = score on word-overlap traps.</Fig>
        </div>
        <table className="heat">
          <thead><tr><th>Model</th>{Object.keys(b).map(d => <th key={d} className="num">{d}</th>)}{cols.map(c => <th key={c} className="num">{c.split("_")[0]} non-ent</th>)}</tr></thead>
          <tbody>{models.map(m => (
            <tr key={m}><td className="mono small">{short(m)}</td>{Object.keys(b).map(d => <td key={d} className="num">{pct(b[d][m]?.accuracy)}</td>)}
              {cols.map(c => { const v = b.hans?.[m]?.[`${c}/non_entailment`]; return <td key={c} className="cell" style={heat(v === undefined ? null : 1 - v)}>{pct(v, 0)}</td>; })}</tr>))}</tbody>
        </table>
      </div>
    </div>
  );
}

function avgGain(r: any) {
  const g = Object.values(r.models).map((v: any) => v.policies.ucb?.vs_random?.relative_gain).filter((x: any) => x != null) as number[];
  return g.length ? `${Math.round((g.reduce((a, b) => a + b, 0) / g.length) * 100)}%` : "—";
}

function RQ1({ r }: { r: any }) {
  const models = Object.keys(r.models);
  const [m, setM] = useState(models[0]);
  const row = r.models[m];
  const data = models.map(k => Object.fromEntries([["name", k], ...POL.map(p => [p, r.models[k].policies[p]?.efficiency_mean])]));
  const g = (x: any) => x?.vs_random?.relative_gain != null ? `${x.vs_random.relative_gain >= 0 ? "+" : ""}${(x.vs_random.relative_gain * 100).toFixed(1)}%` : "—";
  return (
    <div className="panel">
      <h3>Adaptive vs fixed / random selection — {r.dataset}</h3>
      <Context q="Does a bandit find failures faster than random?"
        take={<>{r.dataset === "hans" ? "Yes" : "Only slightly"}: UCB finds about <b>{avgGain(r)}</b> more failures per query than random{r.dataset === "hans" ? "" : " (one edit type dominates here)"}.</>} />
      <GroupBars data={data} keys={POL} />
      <Fig n="5">Failures per query, same budget for all. Higher is better.</Fig>
      <div className="grid g-wide" style={{ marginTop: 22 }}>
        <table>
          <thead><tr><th>Model</th><th className="num">budget</th>{POL.map(p => <th key={p} className="num">{p}</th>)}<th className="num">UCB vs rnd</th><th className="num">p</th></tr></thead>
          <tbody>{models.map(k => { const p = r.models[k].policies; return (
            <tr key={k} className={`click ${k === m ? "sel" : ""}`} onClick={() => setM(k)}><td className="mono small">{short(k)}</td><td className="num">{r.models[k].budget}</td>
              {POL.map(pp => <td key={pp} className="num">{p[pp]?.efficiency_mean.toFixed(3)}</td>)}
              <td className="num" style={{ color: "var(--accent)" }}>{g(p.ucb)}</td><td className="num">{p.ucb?.vs_random?.p?.toFixed(3)}</td></tr>); })}</tbody>
        </table>
        <div>
          <h4>{m}</h4>
          <Curves height={240} series={Object.entries(row.policies).map(([p, v]: any) => ({ name: p, points: v.curve }))} />
          <Fig n="6">Click a model in the table to see its curve.</Fig>
        </div>
      </div>
    </div>
  );
}

function Ablation({ r }: { r: any }) {
  const data = Object.entries(r.models).map(([m, v]: any) => ({ name: m, "full validation": v.validation_full.failures, "rules only": v.validation_rules_only.failures, "no validation": v.validation_none.failures }));
  return (
    <div className="panel">
      <h3>Ablations — {r.dataset}</h3>
      <Context q="Do the validity checks matter?"
        take="Yes. Without them, some reported failures come from broken edits." />
      <div className="grid g-wide">
        <div>
          <GroupBars data={data} keys={["full validation", "rules only", "no validation"]} />
          <Fig n="7">Extra height above "full validation" = fake failures.</Fig>
        </div>
        <table>
          <thead><tr><th>Model</th><th className="num">inflation</th><th className="num">UCB</th><th className="num">− redund.</th><th className="num">+ cost</th></tr></thead>
          <tbody>{Object.entries(r.models).map(([m, v]: any) => (
            <tr key={m}><td className="mono small">{short(m)}</td><td className="num">{pct(v.validation_none.inflation_share)}</td><td className="num">{v.ucb.efficiency_mean.toFixed(3)}</td>
              <td className="num">{v.ucb_no_redundancy_penalty.efficiency_mean.toFixed(3)}</td><td className="num">{v.ucb_query_cost_penalty.efficiency_mean.toFixed(3)}</td></tr>))}</tbody>
        </table>
      </div>
    </div>
  );
}

function RQ2({ r }: { r: any }) {
  if (r.error) return <div className="panel">RQ2: {r.error}</div>;
  const rows = [["flip_only", "flip only (baseline)"], ["rules", "linguistic rules"], ["logreg_intervention_only", "logreg · intervention only"], ["logreg", "logreg · all features"],
    ["ablation_no_structural", "logreg − structural"], ["ablation_no_confidence", "logreg − confidence"], ["ablation_no_intervention_type", "logreg − intervention type"]];
  const data = rows.filter(([k]) => r[k]).map(([k, l]) => ({ name: l, value: r[k].macro_f1 }));
  return (
    <div className="panel">
      <h3>Failure attribution on synthetic models with known shortcuts</h3>
      <Context q="Can we tell which shortcut caused a failure?"
        take={<>Partly. Best method scores <b>{r.logreg?.macro_f1.toFixed(2)}</b> F1, vs <b>{r.flip_only?.macro_f1.toFixed(2)}</b> for the simple baseline.</>} />
      <div className="grid g-wide">
        <div>
          <HBars data={data} highlight="logreg · all features" />
          <Fig n="8">Accuracy of each method (macro-F1). Higher is better.</Fig>
        </div>
        <table>
          <thead><tr><th>Synthetic model</th><th>planted</th><th className="num">from planted</th><th>rules say</th></tr></thead>
          <tbody>{Object.entries(r.model_level).map(([m, v]: any) => (
            <tr key={m}><td className="mono small">{short(m)}</td><td className="small">{v.true.replace(/_/g, " ")}</td><td className="num">{pct(v.planted_branch_share, 0)}</td>
              <td className={`small ${v.true === v.top_rule_category ? "" : "err"}`}>{v.top_rule_category?.replace(/_/g, " ")}</td></tr>))}</tbody>
        </table>
      </div>
    </div>
  );
}

function RQ3({ r }: { r: any }) {
  const models = Object.keys(r.models);
  const tests = Object.entries(r.tests) as [string, any][];
  return (
    <div className="panel">
      <h3>Predictive validity: {r.source} diagnostics → independent held-out error</h3>
      <Context q="Do our test scores predict errors on other datasets?"
        take="Weakly. Distractor sensitivity tracks ANLI errors, but once plain accuracy is held fixed that link disappears (partial ρ)." />
      <div className="grid g3">
        {tests.filter(([, v]) => v.diagnostic.n > 0).map(([k, v]) => {
          const [score, target] = k.split("->");
          const pts = models.map(m => ({ name: m, x: r.models[m].scores[score], y: r.models[m].heldout[target] })).filter(p => p.x != null && p.y != null);
          return (
            <div key={k}>
              <h4 style={{ fontSize: 17 }}>{score.replace(/_/g, " ")} → {target.replace(/_error$/, "").replace(/_/g, " ")}</h4>
              <ScatterPlot points={pts} xLabel={`${score} failure`} yLabel="held-out error" height={200} />
              <p className="small mono">ρ = {v.diagnostic.rho?.toFixed(2)} {v.diagnostic.ci95?.[0] != null && `[${v.diagnostic.ci95[0].toFixed(2)}, ${v.diagnostic.ci95[1].toFixed(2)}]`} <span className="muted">· accuracy-only ρ = {v.accuracy_only_baseline.rho?.toFixed(2)}</span>
                {v.diagnostic_controlling_accuracy?.rho != null && <><br /><span className="muted">partial ρ, accuracy held fixed = {v.diagnostic_controlling_accuracy.rho.toFixed(2)} (p = {v.diagnostic_controlling_accuracy.p.toFixed(2)})</span></>}</p>
            </div>
          );
        })}
      </div>
      {tests.filter(([, v]) => v.diagnostic.n === 0).map(([k]) => <p key={k} className="small muted"><b className="mono">{k}</b> — not enough tests to measure.</p>)}
      <Fig n="9">One dot per model. ρ near ±1 = strong link. The partial ρ asks whether the score adds anything beyond plain MNLI accuracy.</Fig>
    </div>
  );
}
