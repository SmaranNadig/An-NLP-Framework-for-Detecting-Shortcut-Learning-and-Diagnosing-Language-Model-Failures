import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, pct } from "../api";
import { Glossary, Info, PageHead, Pipeline, Plain, Term } from "../components";
import { NAV } from "../nav";

/** What each page is for, and when to use it. Order follows the top navigation. */
const PAGE_USE: Record<string, string> = {
  "/learn": "You are new to AI or statistics: the basics, how to read every chart, and a dictionary of every term.",
  "/playground": "You want to see, on one sentence pair you write, exactly which edits a model fails and why.",
  "/experiments": "You want numbers: run many pairs through a model under a fixed query budget.",
  "/compare": "You have several finished runs and want to see which model breaks where.",
  "/robustness": "You want one pooled matrix across every run, with tighter confidence intervals.",
  "/models": "You want to know what a model is, what it was trained on and how it scored.",
  "/studies": "You want the research answers: the controlled study across 16 models and 10 seeds.",
  "/repair": "You want to see whether the diagnosed shortcut can be trained away, and at what cost.",
};

export default function Overview() {
  const [cat, setCat] = useState<any[] | null>(null);
  const [fix, setFix] = useState<any>(null);
  useEffect(() => {
    api.catalog().then(setCat).catch(() => setCat([]));
    api.study("debias").then(setFix).catch(() => setFix(null));
  }, []);
  const targets = (cat ?? []).filter(m => m.role === "target" && m.results?.mnli != null);
  const modern = targets.filter(m => (m.results.mnli ?? 0) > 0.85);
  const avg = (xs: number[]) => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
  const modernMnli = avg(modern.map(m => m.results.mnli));
  const modernConst = avg(modern.map(m => m.results.hans_constituent).filter((x: any) => x != null));
  const fixLine = fixSummary(fix);

  return (
    <div className="reveal">
      <PageHead eyebrow="Benchmark Forensics" title="Is a high benchmark score real understanding?"
        aside={<>Language models can reach high accuracy on <Term t="NLI" /> benchmarks by learning <Term t="shortcut">shortcuts</Term>, surface patterns that happen to predict the label, instead of meaning. This platform finds those shortcuts with small, controlled sentence edits, names which shortcut caused each failure, checks that the diagnosis predicts errors elsewhere, and then tries to train the shortcut away.</>}>
        <Pipeline />
      </PageHead>

      <Plain title="New here?">
        <p>This platform checks whether AI language models really understand sentences or just spot surface patterns. You don't need any background: every page has green boxes like this that explain it in everyday words, and every dotted word or "i" explains itself when you hover or tap it.</p>
        <p>Best route for a first visit: <Link to="/learn">Learn</Link> (5 minutes of basics) → <Link to="/playground">Playground</Link> (try a sentence yourself) → <Link to="/studies">Findings</Link> (the results).</p>
      </Plain>
      <section className="split">
        <div className="panel">
          <h3>The problem in one example</h3>
          <div className="pair" style={{ marginTop: 6 }}>
            <span className="k">Premise</span><span className="sent">The doctor near the lawyer saw the actor.</span>
            <span className="k">Hypothesis</span><span className="sent">The lawyer saw the actor.</span>
            <span className="k">Correct answer</span><span><b>not entailed</b>: it was the doctor who saw the actor.</span>
            <span className="k">A typical model</span><span><span className="badge b-fail">entailment</span> because every word of the hypothesis appears in the premise.</span>
          </div>
          <p className="small" style={{ marginTop: 12 }}>The model is "right" on most benchmark items for the wrong reason: it checks word overlap. A benchmark score cannot show this; a targeted edit can. Try this exact pair, or your own, in the <Link to="/playground">Playground</Link>.</p>
        </div>
        <div className="panel">
          <h3>At a glance</h3>
          <div className="figures" style={{ gridTemplateColumns: "repeat(2, minmax(0, 1fr))", marginBottom: 0 }}>
            <div className="stat"><div className="l">Models under test <Info k="target model" /></div><div className="v">{cat ? targets.length : "…"}</div><div className="s">+ 4 synthetic, 3 judges{cat && cat.some(m => m.role === "fine-tuned") ? `, ${cat.filter(m => m.role === "fine-tuned").length} fine-tuned` : ""}</div></div>
            <div className="stat"><div className="l">Edit types <Info k="intervention" /></div><div className="v">8</div><div className="s">CheckList + all 3 HANS heuristics</div></div>
            <div className="stat"><div className="l">Modern models on MNLI <Info k="MNLI" /></div><div className="v">{pct(modernMnli, 0)}</div><div className="s">the score everyone reports</div></div>
            <div className="stat"><div className="l">…on HANS constituent traps <Info k="constituent shortcut" /></div><div className="v hot">{pct(modernConst, 0)}</div><div className="s">same models, shortcut exposed</div></div>
          </div>
        </div>
      </section>

      <div className="section-title">Four questions, four answers</div>
      <Plain>The project asks four research questions (RQ1–RQ4). Each card gives the short answer; click it for the evidence. In short: smart testing finds problems faster (RQ1), the platform can usually name the cause (RQ2), some of its tests predict mistakes elsewhere (RQ3), and the problems can be partly trained away (RQ4).</Plain>
      <div className="grid g2">
        {[
          ["RQ1", "Can adaptive testing find failures faster?", "Yes. A bandit that learns which edits work finds about twice as many failures per query as random on HANS, close to a perfect-knowledge oracle.", "/studies#rq1"],
          ["RQ2", "Can we name the shortcut behind a failure?", "Largely. On models with a planted shortcut, a classifier using edit features plus word-occlusion evidence names the cause with 0.85 macro-F1.", "/studies#rq2"],
          ["RQ3", "Do the diagnoses predict errors on other datasets?", "Partly. Constituent failures predict HANS constituent errors even after controlling for accuracy; most other links mostly restate accuracy.", "/studies#rq3"],
          ["RQ4", "Can the shortcut be trained away?", fixLine ?? "Run the Fix & re-test study to answer this.", "/repair"],
        ].map(([k, q, a, to]) => (
          <Link key={k} to={to} className="qcard">
            <span className="k">{k}</span><span className="q">{q}</span><span className="a">{a}</span><span className="go">See the evidence →</span>
          </Link>
        ))}
      </div>

      <div className="section-title">Where to go</div>
      <div className="panel">
        <table>
          <thead><tr><th style={{ width: 170 }}>Page</th><th>What it shows</th><th>Use it when…</th></tr></thead>
          <tbody>{NAV.filter(([to]) => to !== "/").map(([to, label, tip]) => (
            <tr key={to}><td><Link to={to}><b>{label}</b></Link></td><td className="small">{tip}.</td><td className="small muted">{PAGE_USE[to]}</td></tr>))}</tbody>
        </table>
      </div>

      <section className="split">
        <div className="panel">
          <h3>Datasets</h3>
          <table>
            <thead><tr><th>Dataset</th><th>What it is</th><th>Role here</th></tr></thead>
            <tbody>
              <tr><td><b>MNLI</b></td><td className="small">433k crowd-written premise/hypothesis pairs across ten genres.</td><td className="small">Training data of most models; source of natural edits; in-distribution accuracy.</td></tr>
              <tr><td><b>HANS</b></td><td className="small">30k template pairs where word overlap, subsequence and constituent shortcuts all give the wrong answer.</td><td className="small">The shortcut stress test; source of controlled edits; held-out target in RQ3 and RQ4.</td></tr>
              <tr><td><b>ANLI R1</b></td><td className="small">Pairs written by people to fool a strong model.</td><td className="small">Held-out "hard" error in RQ3; robustness check in RQ4.</td></tr>
            </tbody>
          </table>
        </div>
        <div className="panel">
          <h3>Why trust the failures?</h3>
          <p className="small">An automatic edit can be wrong. Every edit passes grammar and edit-specific rules, a fluency check and a meaning check, and is labelled by a reliability-weighted <Term t="judge ensemble" /> of three independent models before it counts. Failures on edits that fail these checks are discarded, and the Human review tab on every run lets you audit the rest.</p>
          <Glossary only={["entailment", "non-entailment", "shortcut", "validated failure", "intervention", "bandit"]} title="Key terms" />
        </div>
      </section>
    </div>
  );
}

/** One sentence per base model: best method by overall HANS, its cost on MNLI, and whether it is a real fix
 *  (overall HANS up) or a trade (entailed pairs fall by more than 5 points). */
function fixSummary(d: any): string | null {
  const bases = Object.entries(d?.bases ?? {}) as [string, any][];
  if (!bases.length) return null;
  const parts = bases.map(([name, B]) => {
    const a = B.arms; if (!a?.baseline) return "";
    const best = ["cad", "poe"].filter(k => a[k]).sort((x, y) => a[y].hans.mean - a[x].hans.mean)[0];
    if (!best) return "";
    const m = best === "cad" ? "counterfactuals" : "product of experts";
    const e0 = a.baseline.hans_entailment.mean, e1 = a[best].hans_entailment.mean;
    const trade = e0 - e1 > 0.05;
    return `${name}: ${m} moves HANS ${pct(a.baseline.hans.mean, 0)} → ${pct(a[best].hans.mean, 0)} (not-entailed ${pct(a.baseline.hans_non_entailment.mean, 0)} → ${pct(a[best].hans_non_entailment.mean, 0)}), MNLI ${pct(a.baseline.mnli.mean, 0)} → ${pct(a[best].mnli.mean, 0)}${trade ? `, but entailed pairs fall ${pct(e0, 0)} → ${pct(e1, 0)}: a trade, not a fix` : ""}.`;
  }).filter(Boolean);
  return parts.length ? `Partly. ${parts.join(" ")}` : null;
}
