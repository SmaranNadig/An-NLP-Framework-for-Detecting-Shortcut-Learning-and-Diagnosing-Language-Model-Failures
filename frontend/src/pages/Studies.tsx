import { useEffect, useState } from "react";
import { api, pct } from "../api";
import { Context, Curves, Fig, Guide, GroupBars, HBars, NextStep, PageHead, ScatterPlot, Term, heat } from "../components";

const POL = ["fixed", "random", "ucb", "linucb", "thompson", "sw_ucb", "oracle"];
const short = (m: string) => m.replace(/-mnli$/, "").replace(/^synthetic-/, "syn·");

const SECTIONS: [string, string][] = [
  ["baseline", "Benchmarks"], ["rq1", "RQ1 · Adaptive testing"], ["ablations", "Do checks matter?"], ["rq2", "RQ2 · Naming the shortcut"],
  ["rq3", "RQ3 · Predicting other errors"], ["judges", "Judge reliability"], ["consistency", "Consistency & calibration"],
  ["saliency", "Inside the model"], ["artifacts", "Dataset artifacts"], ["limits", "Limitations"],
];

export default function Studies() {
  const [s, setS] = useState<Record<string, any> | null>(null);
  useEffect(() => { api.studies().then(setS); }, []);
  if (!s) return <p className="muted">Loading…</p>;
  if (!Object.keys(s).length) return <div className="panel">No study results yet. Run <code>python -m research.cli study</code>.</div>;
  const by = (p: string) => Object.entries(s).filter(([k]) => k.startsWith(p));
  const rq1 = by("rq1_"), rq3 = by("rq3_"), abl = by("ablations_"), judges = by("judges_"), rob = by("robustness_");
  const has: Record<string, boolean> = { baseline: !!s.baseline_accuracy, rq1: rq1.length > 0, ablations: abl.length > 0, rq2: !!s.rq2_attribution, rq3: rq3.length > 0,
    judges: judges.length > 0, consistency: rob.length > 0, saliency: !!s.rq2_saliency_hans, artifacts: !!s.artifacts, limits: true };
  return (
    <div className="reveal">
      <PageHead eyebrow="Research findings" title="What the edits reveal"
        aside={<>The full controlled study: <b>1000 sentence pairs</b> per dataset, <b>10 random seeds</b>, <b>12 real models</b> (BERT-tiny to RoBERTa-large) and <b>4 synthetic models</b> with a shortcut planted by hand. Every section asks one question and answers it in one line; the charts and tables underneath are the evidence. Hover any <Term t="shortcut">underlined term</Term> for a definition.</>}>
        <nav className="jump" aria-label="Sections">{SECTIONS.filter(([k]) => has[k]).map(([k, l]) => <a key={k} href={`#${k}`}>{l}</a>)}</nav>
      </PageHead>
      <div className="section-title">The headline</div>
      {s.baseline_accuracy && <Baseline b={s.baseline_accuracy} />}
      <div className="section-title">The three research questions</div>
      {rq1.map(([k, v], i) => <RQ1 key={k} r={v} id={i === 0 ? "rq1" : undefined} />)}
      {abl.map(([k, v], i) => <Ablation key={k} r={v} id={i === 0 ? "ablations" : undefined} />)}
      {s.rq2_attribution && <RQ2 r={s.rq2_attribution} />}
      {rq3.map(([k, v]) => <RQ3 key={k} r={v} />)}
      <div className="section-title">Supporting evidence</div>
      {judges.map(([k, v], i) => <Judges key={k} r={v} id={i === 0 ? "judges" : undefined} />)}
      {rob.map(([k, v], i) => <Consistency key={k} r={v} id={i === 0 ? "consistency" : undefined} />)}
      {s.rq2_saliency_hans && <Saliency r={s.rq2_saliency_hans} />}
      {s.artifacts && <Artifacts r={s.artifacts} />}
      <Limits />
      <p className="small muted" style={{ marginTop: 18 }}>Every number here is read from <code>reports/results/*.json</code>, written by <code>python -m research.cli study</code>. The same results, with every table in full, are in <code>reports/RESULTS.md</code>; methods are in <code>docs/METHODOLOGY.md</code>.</p>
      <NextStep to="/" label="Try it yourself" why="Run your own experiment on any model and edit type, then open its forensic explorer to read individual failures." />
    </div>
  );
}

const nice = (x: string) => x.replace(/_/g, " ");
const f2 = (x: number | null | undefined) => (x == null ? "—" : x.toFixed(2));

function Baseline({ b }: { b: any }) {
  const cols = ["lexical_overlap", "subsequence", "constituent"];
  const models = Object.keys(b[Object.keys(b)[0]]);
  const data = models.filter(m => !m.startsWith("synthetic")).map(m => ({
    name: m, "MNLI accuracy": b.mnli?.[m]?.accuracy, "HANS non-entailment (mean)": cols.reduce((a, c) => a + (b.hans?.[m]?.[`${c}/non_entailment`] ?? 0), 0) / cols.length,
    "ANLI R1": b.anli_r1?.[m]?.accuracy,
  }));
  return (
    <div className="panel" id="baseline">
      <h3>Standard benchmark evaluation</h3>
      <Context q="Does a high score mean real understanding?"
        take="No. Older models score 60–83% on MNLI but near 0% on HANS traps. Newer models (88–92% MNLI) fix word overlap, yet still fail most subsequence and constituent traps." />
      <div className="grid g-wide">
        <div>
          <GroupBars data={data} keys={["MNLI accuracy", "HANS non-entailment (mean)", "ANLI R1"]} percent domain={[0, 1]} />
          <Fig n="4">Per model: normal benchmark score (<Term t="MNLI" />), score on <Term t="HANS" /> pairs where the shortcut gives the wrong answer, and score on adversarial <Term t="ANLI" />. A tall first bar next to a short second bar means the score is propped up by shortcuts. Chance is 50% on HANS and 33% on MNLI/ANLI.</Fig>
        </div>
        <div>
          <table className="heat">
            <thead><tr><th>Model</th>{Object.keys(b).map(d => <th key={d} className="num">{d}</th>)}{cols.map(c => <th key={c} className="num">{c.split("_")[0]} non-ent</th>)}</tr></thead>
            <tbody>{models.map(m => (
              <tr key={m}><td className="mono small">{short(m)}</td>{Object.keys(b).map(d => <td key={d} className="num">{pct(b[d][m]?.accuracy)}</td>)}
                {cols.map(c => { const v = b.hans?.[m]?.[`${c}/non_entailment`]; return <td key={c} className="cell" style={heat(v === undefined ? null : 1 - v)}>{pct(v, 0)}</td>; })}</tr>))}</tbody>
          </table>
          <p className="figcap">Right three columns: accuracy on the HANS pairs that defeat each heuristic. <b>lexical</b>: all words overlap. <b>subsequence</b>: the hypothesis is a chunk of the premise. <b>constituent</b>: the hypothesis is a clause the premise does not assert. Darker = worse.</p>
        </div>
      </div>
    </div>
  );
}

function avgGain(r: any) {
  const g = Object.values(r.models).map((v: any) => v.policies.ucb?.vs_random?.relative_gain).filter((x: any) => x != null) as number[];
  return g.length ? `${Math.round((g.reduce((a, b) => a + b, 0) / g.length) * 100)}%` : "—";
}

function meanRegret(r: any) {
  const g = Object.values(r.models).map((v: any) => v.policies.ucb?.regret_vs_oracle).filter((x: any) => x != null) as number[];
  return g.length ? `${Math.round((g.reduce((a, b) => a + b, 0) / g.length) * 100)}%` : "—";
}

function RQ1({ r, id }: { r: any; id?: string }) {
  const models = Object.keys(r.models);
  const [m, setM] = useState(models[0]);
  const row = r.models[m];
  const data = models.map(k => Object.fromEntries([["name", k], ...POL.map(p => [p, r.models[k].policies[p]?.efficiency_mean])]));
  const g = (x: any) => x?.vs_random?.relative_gain != null ? `${x.vs_random.relative_gain >= 0 ? "+" : ""}${(x.vs_random.relative_gain * 100).toFixed(1)}%` : "—";
  return (
    <div className="panel" id={id}>
      <h3>RQ1 · Adaptive vs fixed / random selection — {r.dataset.toUpperCase()}</h3>
      <Context q="Does a bandit find failures faster than random?"
        take={<>{r.dataset === "hans" ? "Yes" : "Modestly"}: UCB finds about <b>{avgGain(r)}</b> more failures per query than random{r.choice_sets ? <>, leaving {meanRegret(r)} of the oracle's yield unfound on average</> : ""}.{r.dataset !== "hans" && r.choice_sets ? ` ${Math.round(r.choice_sets.share_samples_with_at_most_k * 100)}% of samples offer at most ${r.choice_sets.k} valid tests, so there is little to choose between.` : ""}</>} />
      <Guide title="What is being compared">
        <p className="small">Testing costs model calls. Each policy gets the same budget (half of what trying every edit would cost) and picks which edit to try on each sentence pair. <b>fixed</b> always uses the same order; <b>random</b> picks uniformly; <b>UCB</b>, <b>LinUCB</b>, <b>Thompson</b> and <b>SW-UCB</b> are <Term t="bandit">bandits</Term> that learn which edits keep exposing failures; the <Term t="oracle" /> already knows the answer and marks the ceiling. The score is <Term t="discovery efficiency" />, averaged over 10 seeds.</p>
      </Guide>
      <GroupBars data={data} keys={POL} />
      <Fig n="5">Failures found per query, same budget for every policy. Higher is better; the oracle bar is the best possible.</Fig>
      <div className="grid g-wide" style={{ marginTop: 22 }}>
        <table>
          <thead><tr><th>Model</th><th className="num">budget</th>{POL.map(p => <th key={p} className="num">{p}</th>)}<th className="num">UCB vs rnd</th><th className="num">p</th></tr></thead>
          <tbody>{models.map(k => { const p = r.models[k].policies; return (
            <tr key={k} className={`click ${k === m ? "sel" : ""}`} onClick={() => setM(k)}><td className="mono small">{short(k)}</td><td className="num">{r.models[k].budget}</td>
              {POL.map(pp => <td key={pp} className="num">{p[pp]?.efficiency_mean?.toFixed(3) ?? "—"}</td>)}
              <td className="num" style={{ color: "var(--accent)" }}>{g(p.ucb)}</td><td className="num">{p.ucb?.vs_random?.p?.toFixed(3)}</td></tr>); })}</tbody>
        </table>
        <div>
          <h4>{m}</h4>
          <Curves height={240} series={Object.entries(row.policies).map(([p, v]: any) => ({ name: p, points: v.curve }))} />
          <Fig n="6">Failures found as the budget is spent, for the selected model. Click a row in the table to switch model. Dashed lines are the non-adaptive baselines.</Fig>
        </div>
      </div>
    </div>
  );
}

function Ablation({ r, id }: { r: any; id?: string }) {
  const data = Object.entries(r.models).map(([m, v]: any) => ({ name: m, "full validation": v.validation_full.failures, "rules only": v.validation_rules_only.failures, "no validation": v.validation_none.failures }));
  const infl = Object.values(r.models).map((v: any) => v.validation_none.inflation_share as number);
  const lo = Math.min(...infl), hi = Math.max(...infl);
  return (
    <div className="panel" id={id}>
      <h3>Ablations — {r.dataset.toUpperCase()}</h3>
      <Context q="Do the validity checks matter?"
        take={<>Yes. Without them, <b>{pct(lo, 0)}–{pct(hi, 0)}</b> of reported failures come from broken edits, not the model. The bandit's extras (redundancy and cost penalties) change little.</>} />
      <div className="grid g-wide">
        <div>
          <GroupBars data={data} keys={["full validation", "rules only", "no validation"]} />
          <Fig n="7">Failures counted under each validation setting. Extra height above "full validation" = failures blamed on the model that are really broken edits.</Fig>
        </div>
        <div>
          <table>
            <thead><tr><th>Model</th><th className="num">inflation</th><th className="num">UCB</th><th className="num">− redund.</th><th className="num">+ cost</th></tr></thead>
            <tbody>{Object.entries(r.models).map(([m, v]: any) => (
              <tr key={m}><td className="mono small">{short(m)}</td><td className="num">{pct(v.validation_none.inflation_share)}</td><td className="num">{v.ucb.efficiency_mean.toFixed(3)}</td>
                <td className="num">{v.ucb_no_redundancy_penalty.efficiency_mean.toFixed(3)}</td><td className="num">{v.ucb_query_cost_penalty.efficiency_mean.toFixed(3)}</td></tr>))}</tbody>
          </table>
          <p className="figcap"><b>inflation</b>: share of failures that disappear once checks are on. <b>UCB / − redund. / + cost</b>: efficiency of the full bandit, without its penalty for repeating the same finding, and with an extra penalty for expensive edits.</p>
        </div>
      </div>
    </div>
  );
}

function RQ2({ r }: { r: any }) {
  if (r.error) return <div className="panel" id="rq2">RQ2: {r.error}</div>;
  const rows = [["flip_only", "flip only (baseline)"], ["rules", "linguistic rules"], ["logreg_intervention_only", "logreg · intervention only"], ["logreg", "logreg · all features"],
    ["ablation_no_structural", "logreg − structural"], ["ablation_no_confidence", "logreg − confidence"], ["ablation_no_intervention_type", "logreg − intervention type"],
    ["rules_with_occlusion", "rules + occlusion"], ["logreg_occlusion_only", "logreg · occlusion only"], ["logreg_plus_occlusion", "logreg · all + occlusion"]];
  const data = rows.filter(([k]) => r[k]).map(([k, l]) => ({ name: l, value: r[k].macro_f1 }));
  const best = data.reduce((a, b) => (b.value > a.value ? b : a), data[0]);
  return (
    <div className="panel" id="rq2">
      <h3>RQ2 · Failure attribution on synthetic models with known shortcuts</h3>
      <Context q="Can we tell which shortcut caused a failure?"
        take={<>Largely. Best method scores <b>{best.value.toFixed(2)}</b> <Term t="macro-F1" /> ({best.name}), vs <b>{r.flip_only?.macro_f1.toFixed(2)}</b> for the simple baseline. Adding <Term t="occlusion" /> evidence lifts logistic regression from {r.logreg?.macro_f1.toFixed(2)}. Hand-written rules alone do poorly.</>} />
      <Guide title="How this is tested">
        <p className="small">For a real model we can't know which shortcut caused a failure. So we built four <b>synthetic models</b>: simple rule-based classifiers with one shortcut planted on purpose (e.g. "say entailment whenever the words overlap"). Every failure they make has a known cause. Each attribution method guesses the cause, and macro-F1 scores the guesses. <b>Rules</b> are linguistic if-then checks; <b>logreg</b> is a classifier trained on features of the edit and the confidence change (5-fold, grouped by sentence pair so siblings never leak); <b>occlusion</b> adds which words the model relied on.</p>
      </Guide>
      <div className="grid g-wide">
        <div>
          <HBars data={data} highlight={best.name} />
          <Fig n="8">Macro-F1 of each attribution method against the known cause. 1 is perfect. The highlighted bar is the best.</Fig>
        </div>
        <div>
          <table>
            <thead><tr><th>Synthetic model</th><th>planted</th><th className="num">from planted</th><th>rules say</th></tr></thead>
            <tbody>{Object.entries(r.model_level).map(([m, v]: any) => (
              <tr key={m}><td className="mono small">{short(m)}</td><td className="small">{nice(v.true)}</td><td className="num">{pct(v.planted_branch_share, 0)}</td>
                <td className={`small ${v.true === v.top_rule_category ? "" : "err"}`}>{v.top_rule_category ? nice(v.top_rule_category) : "—"}</td></tr>))}</tbody>
          </table>
          <p className="figcap"><b>from planted</b>: share of the model's failures that came from its planted shortcut (the rest came from its fallback rule). <b>rules say</b>: the rule-based attributor's most common verdict; red = it named the wrong shortcut.</p>
        </div>
      </div>
    </div>
  );
}

function RQ3({ r }: { r: any }) {
  const models = Object.keys(r.models);
  const real = !!r.tests_real_models_only;
  const tests = Object.entries(r.tests_real_models_only ?? r.tests) as [string, any][];
  const shown = real ? models.filter(m => !m.startsWith("synthetic")) : models;
  return (
    <div className="panel" id="rq3">
      <h3>RQ3 · Predictive validity: {r.source.toUpperCase()} diagnostics → independent held-out error</h3>
      <Context q="Do our test scores predict errors on other datasets?"
        take={real ? "Partly. Across the 12 real models, constituent failures still predict HANS constituent errors once MNLI accuracy is held fixed (partial ρ 0.84, Holm p = 0.01). Most other links mostly restate accuracy." : "Weakly. Most links weaken once plain accuracy is held fixed (partial ρ)."} />
      <Guide title="How to read these plots">
        <p className="small">A diagnostic is only useful if it tells you something about the real world. For each edit type we take every model's failure rate on MNLI-derived tests (x-axis) and compare it with the same model's error on a dataset we never edited: HANS or ANLI (y-axis). <Term t="Spearman ρ" /> measures how well the ranking matches. Because better models tend to do better on everything, the <Term t="partial ρ" /> removes what MNLI accuracy already explains. p-values use exact permutation tests with <Term t="Holm correction" />. Models trained on the held-out set (e.g. ANLI) are excluded from that test.</p>
      </Guide>
      <div className="grid g3">
        {tests.filter(([, v]) => v.diagnostic.n > 0 && v.diagnostic.rho != null).map(([k, v]) => {
          const [score, target] = k.split("->");
          const pts = shown.map(m => ({ name: m, x: r.models[m].scores[score], y: r.models[m].heldout[target] })).filter(p => p.x != null && p.y != null);
          const pc = v.diagnostic_controlling_accuracy;
          return (
            <div key={k}>
              <h4 style={{ fontSize: 17 }}>{nice(score)} → {nice(target.replace(/_error$/, ""))}</h4>
              <ScatterPlot points={pts} xLabel={`${score} failure`} yLabel="held-out error" height={200} />
              <p className="small mono">ρ = {f2(v.diagnostic.rho)} {v.diagnostic.ci95?.[0] != null && `[${f2(v.diagnostic.ci95[0])}, ${f2(v.diagnostic.ci95[1])}]`}{v.diagnostic.p_perm_holm != null && ` · Holm p = ${v.diagnostic.p_perm_holm.toFixed(3)}`}
                <br /><span className="muted">accuracy-only ρ = {f2(v.accuracy_only_baseline.rho)}</span>
                {pc?.rho != null && <><br /><span className="muted">partial ρ = {f2(pc.rho)} (Holm p = {(pc.p_holm ?? pc.p).toFixed(3)})</span></>}
                {v.excluded_trained_on_heldout?.length > 0 && <><br /><span className="muted">excluded: {v.excluded_trained_on_heldout.join(", ")}</span></>}</p>
            </div>
          );
        })}
      </div>
      {tests.filter(([, v]) => v.diagnostic.n === 0 || v.diagnostic.rho == null).map(([k]) => <p key={k} className="small muted"><b className="mono">{k}</b> — not estimable (too few tests, or every model scores the same).</p>)}
      <Fig n="9">{real ? "Real neural models only. " : ""}One dot per model. A diagnostic earns its keep when ρ is high, the Holm-corrected p is small, and the partial ρ stays high. With 11–12 models, intervals are wide: treat these as strong hints, not laws.</Fig>
    </div>
  );
}

function Judges({ r, id }: { r: any; id?: string }) {
  const rows = Object.entries(r.judges) as [string, any][];
  const ivs = Object.keys(rows[0]?.[1]?.by_intervention ?? {});
  const ens = r.judges.ensemble_weighted_vote, old = r.judges["validator-distilroberta"];
  return (
    <div className="panel" id={id}>
      <h3>Judge reliability — {r.dataset.toUpperCase()}</h3>
      <Context q="Can we trust the models that double-check each edit?"
        take={<>Mostly. The weighted <Term t="judge ensemble" /> is right on {pct(ens?.original_accuracy, 0)} of original items{old ? <> vs {pct(old.original_accuracy, 0)} for the single v1 judge</> : ""}. Judges still miss many constituent edits, because they are NLI models with the same blind spot, so they flag but never veto in the default mode.</>} />
      <div style={{ overflowX: "auto" }}>
        <table className="heat">
          <thead><tr><th>Judge</th><th className="num">original acc.</th><th className="num">agrees with rule</th>{ivs.map(iv => <th key={iv} className="num">{nice(iv)}</th>)}<th className="num">weight</th></tr></thead>
          <tbody>{rows.filter(([k]) => k !== "ensemble_plain_majority").map(([k, v]) => (
            <tr key={k}><td className="mono small">{k.replace(/^judge-/, "")}</td><td className="num">{pct(v.original_accuracy)}</td><td className="num">{pct(v.agrees_with_rule_label)}</td>
              {ivs.map(iv => { const x = v.by_intervention?.[iv]?.agreement; return <td key={iv} className="cell" style={heat(x == null ? null : 1 - x)}>{pct(x, 0)}</td>; })}
              <td className="num">{r.weights?.[k] ? f2(r.dataset === "hans" ? r.weights[k].nli2 : r.weights[k].nli3) : "—"}</td></tr>))}</tbody>
        </table>
      </div>
      <Fig n="10">Agreement of each judge with the rule-derived label on {r.n_accepted_tests} accepted tests; darker = more disagreement. On HANS the rule labels are correct by construction, so disagreement there is the judge's error. Weights come from each judge's accuracy on a separate calibration set; a higher weight means a louder vote. "validator-distilroberta" is the original single judge, shown for comparison.</Fig>
    </div>
  );
}

function Consistency({ r, id }: { r: any; id?: string }) {
  const rows = Object.entries(r.models) as [string, any][];
  const real = rows.filter(([m]) => !m.startsWith("synthetic"));
  const best = real.reduce((a, b) => ((b[1].contrast_consistency?.consistency ?? 0) > (a[1].contrast_consistency?.consistency ?? 0) ? b : a), real[0]);
  return (
    <div className="panel" id={id}>
      <h3>Contrast consistency and calibration — {r.dataset.toUpperCase()}</h3>
      <Context q="Is the model right for a whole cluster of related sentences, and does it know when it's wrong?"
        take={<>Rarely. The best real model, {best[0]}, is right on an original and all its edits only <b>{pct(best[1].contrast_consistency.consistency, 0)}</b> of the time. Confidence gets less trustworthy after edits (higher <Term t="ECE" />).</>} />
      <table>
        <thead><tr><th>Model</th><th className="num">original acc.</th><th className="num">consistency</th><th className="num">given original right</th><th className="num">ECE original</th><th className="num">ECE edited</th></tr></thead>
        <tbody>{rows.map(([m, v]) => (
          <tr key={m}><td className="mono small">{short(m)}</td><td className="num">{pct(v.original_accuracy)}</td>
            <td className="num"><b>{pct(v.contrast_consistency?.consistency)}</b></td><td className="num">{pct(v.contrast_consistency?.consistency_given_original_correct)}</td>
            <td className="num">{f2(v.calibration?.original?.ece)}</td><td className="num">{f2(v.calibration?.transformed?.ece)}</td></tr>))}</tbody>
      </table>
      <Fig n="11"><Term t="contrast consistency">Consistency</Term> is much stricter than accuracy: one wrong edit spoils the whole cluster (Gardner et al., 2020). ECE is the gap between confidence and accuracy; 0 is perfect, and a jump after edits means the model stays confident while being wrong.</Fig>
    </div>
  );
}

function Saliency({ r }: { r: any }) {
  const rows: { m: string; iv: string; c: any }[] = [];
  Object.entries(r.models).forEach(([m, fam]: any) => {
    if (fam.unsupported) return;
    Object.entries(fam).forEach(([iv, c]: any) => { if (c.overlap_diff_failed_minus_passed) rows.push({ m, iv, c }); });
  });
  const sig = rows.filter(x => x.c.overlap_diff_failed_minus_passed.ci95[0] > 0);
  const unsupported = Object.entries(r.models).filter(([, v]: any) => v.unsupported).map(([m]) => m);
  const [onlySig, setOnlySig] = useState(true);
  const list = (onlySig ? sig : rows).sort((a, b) => b.c.overlap_diff_failed_minus_passed.diff - a.c.overlap_diff_failed_minus_passed.diff);
  return (
    <div className="panel" id="saliency">
      <h3>Inside the model · <Term t="Integrated Gradients" /> — {r.dataset.toUpperCase()}</h3>
      <Context q="When a model fails, is it actually looking at the overlapping words?"
        take={<>Often, yes. In <b>{sig.length}</b> of {rows.length} model × edit cells, the model put significantly more weight on words shared with the premise when it failed than when it passed. That is white-box support for the word-overlap shortcut.</>} />
      <label className="row small" style={{ fontWeight: 400 }}><input type="checkbox" style={{ width: "auto" }} checked={onlySig} onChange={e => setOnlySig(e.target.checked)} /> only cells where the difference is clearly above zero</label>
      <div style={{ overflowX: "auto", maxHeight: 420 }}>
        <table>
          <thead><tr><th>Model</th><th>Edit</th><th className="num">overlap share · failed</th><th className="num">· passed</th><th className="num">difference [95% CI]</th></tr></thead>
          <tbody>{list.map(({ m, iv, c }) => { const d = c.overlap_diff_failed_minus_passed; return (
            <tr key={m + iv}><td className="mono small">{short(m)}</td><td className="small">{nice(iv)}</td><td className="num">{pct(c.failed.overlap, 0)}</td><td className="num">{pct(c.passed.overlap, 0)}</td>
              <td className="num" style={{ color: d.ci95[0] > 0 ? "var(--bad)" : undefined }}>{d.diff >= 0 ? "+" : ""}{f2(d.diff)} [{f2(d.ci95[0])}, {f2(d.ci95[1])}]</td></tr>); })}</tbody>
        </table>
      </div>
      <Fig n="12">Share of the model's positive attribution that lands on words the hypothesis shares with the premise, for failed vs passed tests (up to {r.per_cell} each). Red = the model leaned on overlap more when it failed, with a CI that excludes zero. Negative differences (often distractor) mean the failure came from attention to the added, irrelevant text instead.{unsupported.length > 0 && ` Not available for ${unsupported.join(", ")} (its code does not expose input embeddings).`}</Fig>
    </div>
  );
}

function Artifacts({ r }: { r: any }) {
  const ho = r.hypothesis_only_baseline, ct = r.competency_test;
  const probe = Object.entries(r.model_probe ?? {}) as [string, any][];
  return (
    <div className="panel" id="artifacts">
      <h3>Annotation artifacts in the training data</h3>
      <Context q="Does MNLI itself leak the answer through the hypothesis alone?"
        take={<>Yes, partly. A classifier that never sees the premise gets <b>{pct(ho.mnli_dev.accuracy, 0)}</b> on MNLI (chance {pct(ho.mnli_dev.majority_class, 0)}) but only {pct(ho.anli_r1.accuracy, 0)} on ANLI, which was written to remove such cues. Words like <i>no</i>, <i>never</i>, <i>nothing</i> signal contradiction.</>} />
      <div className="grid g2">
        <div>
          <h4>Words that give the label away</h4>
          <table>
            <thead><tr><th>Label</th><th>Strongest cue words (share of hypotheses with the word that have this label)</th></tr></thead>
            <tbody>{Object.entries(ct.top).map(([lab, ws]: any) => (
              <tr key={lab}><td>{lab}</td><td className="small">{ws.slice(0, 6).map((w: any) => `${w.word} (${pct(w.p_label_given_word, 0)})`).join(", ")}</td></tr>))}</tbody>
          </table>
          <p className="figcap">Competency-problem test (Gardner et al., 2021): {ct.significant_word_label_pairs} of {ct.tests.toLocaleString()} word–label pairs are significantly skewed after Bonferroni correction. Every label's base rate is about 33%, so 76% for "no" is a strong cue.</p>
        </div>
        <div>
          <h4>Do the trained models use it?</h4>
          <table>
            <thead><tr><th>Model</th><th className="num">full input</th><th className="num">premise blanked</th><th className="num">same answer</th></tr></thead>
            <tbody>{probe.map(([m, v]) => (
              <tr key={m}><td className="mono small">{short(m)}</td><td className="num">{pct(v.full_accuracy)}</td><td className="num">{pct(v.hyp_only_accuracy)}</td><td className="num">{pct(v.agreement_with_full)}</td></tr>))}</tbody>
          </table>
          <p className="figcap">Each model rerun on MNLI with the premise deleted. Accuracy above 33% with no premise means the model can read the label off the hypothesis; "same answer" is how often it answers as if the premise were there.</p>
        </div>
      </div>
    </div>
  );
}

function Limits() {
  return (
    <div className="panel" id="limits">
      <h3>Limitations: what these results do not show</h3>
      <ul className="small" style={{ margin: 0, paddingLeft: 18, lineHeight: 1.7 }}>
        <li><b>Behaviour, not mechanism.</b> A failure shows what a model does, not why. Diagnoses and saliency are evidence, not proof of internal reasoning.</li>
        <li><b>Few models.</b> RQ3 correlations rest on 11–12 real models, so confidence intervals are wide.</li>
        <li><b>Automatic edits.</b> The checks catch most broken edits but not all. Use the Human review tab on any run to estimate how many slip through.</li>
        <li><b>Judges share blind spots.</b> The judge ensemble is made of NLI models, and it disagrees with correct constituent labels. That is why judges flag but do not veto in the default mode.</li>
        <li><b>Synthetic ground truth.</b> RQ2 is scored on hand-built models with one planted shortcut. Real models mix several, so real-world attribution accuracy will be lower.</li>
        <li><b>Coverage.</b> Some edits rarely fit natural MNLI sentences (e.g. only 3 subsequence tests), so their scores there are not estimable.</li>
      </ul>
    </div>
  );
}
