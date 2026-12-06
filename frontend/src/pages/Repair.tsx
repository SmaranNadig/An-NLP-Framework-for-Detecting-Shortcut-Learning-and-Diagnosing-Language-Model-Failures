import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, pct } from "../api";
import { Context, Curves, Fig, GroupBars, Guide, HeatLegend, NextStep, PageHead, Plain, Term, Th, heat } from "../components";

const ARM_LABEL: Record<string, string> = { baseline: "original", mnli: "+ MNLI (control)", cad: "+ counterfactuals", poe: "+ product of experts" };
const ARMS = ["baseline", "mnli", "cad", "poe"];
const ARM_TIP: Record<string, string> = {
  baseline: "The model as downloaded, before any extra training.",
  mnli: "Extra training on ordinary examples only. The fair comparison: same amount of training, no debiasing.",
  cad: "Extra training where about a third of the examples are tricky edited ones the platform generated and checked.",
  poe: "Extra training on ordinary examples, alongside a shortcut-only model so the shortcut is not rewarded.",
};
const nice = (x: string) => x.replace(/_/g, " ");
const sgn = (x: number | null | undefined, d = 1) => (x == null ? "—" : `${x >= 0 ? "+" : ""}${(x * 100).toFixed(d)} pts`);

export default function Repair() {
  const [d, setD] = useState<any>(undefined);
  const [base, setBase] = useState("");
  useEffect(() => { api.study("debias").then(x => { setD(x); setBase(Object.keys(x.bases)[0]); }).catch(() => setD(null)); }, []);
  if (d === undefined) return <p className="muted">Loading…</p>;
  const head = (
    <PageHead eyebrow="Fix & re-test" title="Can the diagnosed shortcut be trained away?"
      aside={<>Diagnosis is only half the job. Here the framework acts on what it found: it retrains a model with two published debiasing methods, then runs the <b>same diagnosis again</b> on held-out data to see whether the shortcut is gone, and what it cost in normal accuracy.</>} />
  );
  if (!d) return <div className="reveal">{head}<div className="panel">No results yet. Run <code>python -m research.cli debias</code> (about an hour on a laptop GPU), then reload this page.</div></div>;
  const B = d.bases[base];
  return (
    <div className="reveal">
      {head}
      <Method d={d} />
      <Plain title="Choose a model">Each tab shows one starting model. Switch between them: the same methods help one model much more than the other.</Plain>
      <div className="tabs" role="tablist">{Object.keys(d.bases).map(b => <button key={b} className={b === base ? "on" : ""} onClick={() => setBase(b)}>{b}</button>)}</div>
      {B && <BaseView base={base} B={B} d={d} />}
      <Data d={d} />
      <div className="panel">
        <h3>What this does and does not show</h3>
        <ul className="small" style={{ margin: 0, paddingLeft: 18, lineHeight: 1.7 }}>
          <li><b>Held-out by construction.</b> Training uses only MNLI <i>training</i> pairs. The full HANS set, MNLI dev and ANLI R1 are never seen.</li>
          <li><b>In-distribution caveat.</b> The counterfactual arm trains on the same <i>kinds</i> of edit the test suite uses (built from other sentences), so its gains on the test suite are partly expected. Full HANS, built independently from templates, is the fair test.</li>
          <li><b>The control matters.</b> "+ MNLI" gets exactly the same number of training steps. Any gain the other arms show over it comes from the method, not from more training.</li>
          <li><b>Small models, short training.</b> One epoch on 30,000 examples per arm. Larger budgets usually help both methods more.</li>
        </ul>
      </div>
      <NextStep to="/playground" label="Try a repaired model" why="Open the Playground, tick an original model and one of its fine-tuned versions, and watch which edits it now gets right." />
    </div>
  );
}

function Method({ d }: { d: any }) {
  return (
    <section className="split">
      <div className="panel">
        <h3>The experiment</h3>
        <Plain>Think of a student who passes exams by spotting keywords. We give them extra lessons in three different ways, then re-test them on trick questions they have never seen. To be fair, every way gets exactly the same amount of extra study time.</Plain>
        <p className="small">Each starting model is trained further in three ways, with {d.design.seeds.length} random seed{d.design.seeds.length === 1 ? "" : "s"} each. Every way sees the same number of examples ({d.design.n_train_per_arm.toLocaleString()}) and training steps, so only the method differs.</p>
        <dl className="terms">
          <dt>original</dt><dd>The model as downloaded. The "before" picture.</dd>
          <dt>+ MNLI (control)</dt><dd>More of the usual training data. Answers "is any improvement just from extra training?"</dd>
          <dt>+ counterfactuals</dt><dd>About a quarter of the examples (24%) replaced by edits the framework generated <i>and validated</i> from MNLI training sentences (counterfactual augmentation; Kaushik et al., 2020).</dd>
          <dt>+ product of experts</dt><dd>MNLI only, but trained together with a frozen "shortcut-only" model, so examples the shortcut already explains teach little (Clark et al., 2019).</dd>
        </dl>
      </div>
      <div className="panel">
        <h3>How it is judged</h3>
        <Plain>Two things matter: did the model get better at the trick questions (the shortcut test), and did it get worse at ordinary questions (the cost)? A good fix improves the first without hurting the second.</Plain>
        <dl className="terms">
          <dt>Full HANS</dt><dd>All {d.design.evaluation.hans?.toLocaleString()} pairs. The main test: does the shortcut still fool the model?</dd>
          <dt>MNLI dev</dt><dd>{d.design.evaluation.mnli?.toLocaleString()} pairs. The cost check: did normal accuracy drop?</dd>
          <dt>ANLI R1</dt><dd>{d.design.evaluation.anli_r1?.toLocaleString()} adversarial pairs. A second robustness check.</dd>
          <dt>Re-diagnosis</dt><dd>The framework's own test suites from the main study (same tests for every model): failure rate per edit, <Term t="contrast consistency" />, and which shortcuts the diagnosis now names.</dd>
        </dl>
        <p className="figcap">Differences are tested item by item (paired bootstrap, correctness averaged over seeds) against the original and against the control.</p>
      </div>
    </section>
  );
}

function BaseView({ base, B, d }: { base: string; B: any; d: any }) {
  const A = B.arms;
  const arms = ARMS.filter(a => A[a]);
  const best = ["cad", "poe"].filter(a => A[a]).sort((x, y) => (A[y].hans_non_entailment.mean ?? 0) - (A[x].hans_non_entailment.mean ?? 0))[0];
  const c = best ? B.contrasts?.[best] : null;
  const m = (a: string, k: string) => A[a]?.[k]?.mean;
  const rng = (a: string, k: string) => A[a]?.[k]?.seeds?.length > 1 ? ` [${pct(A[a][k].min, 0)}–${pct(A[a][k].max, 0)}]` : "";
  const bars = ["lexical_overlap", "subsequence", "constituent"].map(h => Object.fromEntries([["name", `${nice(h)} (not entailed)`], ...arms.map(a => [ARM_LABEL[a], m(a, `hans_${h}_non_entailment`)])]))
    .concat([Object.fromEntries([["name", "entailed pairs"], ...arms.map(a => [ARM_LABEL[a], m(a, "hans_entailment")])])]);
  const fams = Array.from(new Set(arms.flatMap(a => Object.keys(A[a].family_failure?.hans ?? {})))).sort();
  const cats = Array.from(new Set(arms.flatMap(a => Object.keys(A[a].hans_categories ?? {})))).slice(0, 6);
  const curves = Object.entries(B.models).filter(([, x]: any) => x.training?.loss_curve && x.seed === 0)
    .map(([n, x]: any) => ({ name: ARM_LABEL[x.arm], points: x.training.loss_curve.map((y: number, i: number) => [i * 25, y]) as [number, number][] }));
  const sig = (x: any) => x && x.p != null ? (x.p < 0.05 ? (x.mean_diff > 0 ? "better" : "worse") : "no clear change") : "";
  return (
    <>
      <div className="panel">
        <h3>{base}: before and after</h3>
        <Context q="Did the shortcut go away, and what did it cost?"
          take={best && c ? <>{ARM_LABEL[best]} works best: HANS non-entailment accuracy <b>{pct(m("baseline", "hans_non_entailment"), 0)} → {pct(m(best, "hans_non_entailment"), 0)}</b> ({sgn(c.vs_baseline?.hans_non_entailment?.mean_diff)}; {sgn(c.vs_mnli?.hans_non_entailment?.mean_diff)} over the control). MNLI accuracy {pct(m("baseline", "mnli"), 1)} → {pct(m(best, "mnli"), 1)} ({sig(c.vs_baseline?.mnli)}).
            {" "}{(m("baseline", "hans_entailment") ?? 0) - (m(best, "hans_entailment") ?? 0) > 0.05
              ? <>But read it with the entailed pairs: they go {pct(m("baseline", "hans_entailment"), 0)} → {pct(m(best, "hans_entailment"), 0)}, so overall HANS moves only {pct(m("baseline", "hans"), 1)} → {pct(m(best, "hans"), 1)}. Much of the gain is the model saying "not entailed" more often: a trade, not a fix.</>
              : <>Entailed pairs stay at {pct(m(best, "hans_entailment"), 0)} (was {pct(m("baseline", "hans_entailment"), 0)}), so overall HANS genuinely rises, {pct(m("baseline", "hans"), 1)} → {pct(m(best, "hans"), 1)} ({sgn(c.vs_baseline?.hans?.mean_diff)}).</>}</> : "—"} />
        <Plain>
          <p>The four big numbers are scores on the trick questions where the shortcut gives the wrong answer (50% = guessing). Under each: the ordinary-exam score (MNLI) and the adversarial score (ANLI), so you can see whether the fix had a cost.</p>
          <p>In the chart, each group is one kind of trick question and each colour one version of the model. <b>Watch the last group</b> ("entailed pairs"): if it drops a lot, the model has not really learned, it has just started saying "not entailed" more often.</p>
        </Plain>
        <div className="figures">
          {arms.map(a => (
            <div key={a} className="stat"><div className="l">{ARM_LABEL[a]}</div>
              <div className={`v${a === best ? " hot" : ""}`} style={a === best ? { color: "var(--good)" } : undefined}>{pct(m(a, "hans_non_entailment"), 0)}</div>
              <div className="s">HANS not-entailed{rng(a, "hans_non_entailment")}</div>
              <div className="hint">MNLI {pct(m(a, "mnli"), 1)} · ANLI {pct(m(a, "anli_r1"), 1)}</div></div>))}
        </div>
        <GroupBars data={bars} keys={arms.map(a => ARM_LABEL[a])} percent domain={[0, 1]} />
        <Fig n="1">Accuracy on the full HANS set, split by the shortcut each pair targets (chance = 50%). The first three groups are pairs where the shortcut gives the wrong answer; the last group is pairs where it happens to give the right one. A real fix raises the first three without collapsing the last; a model that just learned to say "not entailed" would fail the last group.</Fig>
      </div>

      <div className="grid g-wide">
        <div className="panel">
          <h3>Every number, with significance</h3>
          <Plain>All the scores side by side. Higher is better for accuracy and consistency; <b>lower</b> is better for test-suite failures.</Plain>
          <div style={{ overflowX: "auto" }}>
            <table>
              <thead><tr><Th text="What is being measured. Hover the column headers for what each version of the model is.">Measure</Th>{arms.map(a => <Th key={a} num text={ARM_TIP[a]}>{ARM_LABEL[a]}</Th>)}</tr></thead>
              <tbody>{[["hans", "HANS (all)"], ["hans_non_entailment", "HANS not-entailed"], ["mnli", "MNLI dev"], ["anli_r1", "ANLI R1"],
                ["suite_failure_hans", "test-suite failures · HANS"], ["suite_failure_mnli", "test-suite failures · MNLI"],
                ["consistency_hans", "contrast consistency · HANS"], ["consistency_mnli", "contrast consistency · MNLI"]].map(([k, l]) => (
                <tr key={k}><td className="small">{l}</td>{arms.map(a => <td key={a} className="num">{pct(m(a, k))}</td>)}</tr>))}</tbody>
            </table>
          </div>
          <p className="figcap">Means over seeds. Test-suite failures and consistency come from re-running the diagnosis on the main study's validated tests; lower failure and higher consistency are better.</p>
        </div>
        <div className="panel">
          <h3>Change vs. control and original</h3>
          <Plain>Is the improvement real or luck? Each cell is the change in points, with a <Term t="p-value" />. Green: clearly better (p below 0.05). Red: clearly worse. Uncoloured: could be luck. "vs control" is the fairest comparison, because the control had the same amount of extra training.</Plain>
          <table>
            <thead><tr><Th k="debiasing">Method</Th><Th text="Which score changed.">Measure</Th><Th num k="control">vs control</Th><Th num k="baseline">vs original</Th></tr></thead>
            <tbody>{["cad", "poe"].filter(a => B.contrasts?.[a]).flatMap(a => ["hans_non_entailment", "mnli", "anli_r1"].map((t, i) => {
              const x = B.contrasts[a].vs_mnli?.[t], y = B.contrasts[a].vs_baseline?.[t];
              const cell = (z: any) => <td className="num" style={{ color: z?.p < 0.05 ? (z.mean_diff > 0 ? "var(--good)" : "var(--bad)") : undefined }}>{sgn(z?.mean_diff)}<div className="muted" style={{ fontSize: 10.5 }}>p={z?.p?.toFixed(3)}</div></td>;
              return <tr key={a + t}>{i === 0 && <td rowSpan={3} className="small"><b>{ARM_LABEL[a]}</b></td>}<td className="small">{t === "hans_non_entailment" ? "HANS not-entailed" : t === "mnli" ? "MNLI dev" : "ANLI R1"}</td>{cell(x)}{cell(y)}</tr>;
            }))}</tbody>
          </table>
          <p className="figcap">Item-level paired bootstrap. Green / red = clearly better / worse (p &lt; 0.05).</p>
        </div>
      </div>

      <div className="panel">
        <h3>Re-running the diagnosis</h3>
        <Plain>After retraining, the platform runs its own original tests again. Each cell is how often an edit still fools the model; lighter is better. The second table counts which shortcut the diagnosis blames, so you can see which shortcuts shrank.</Plain>
        <div style={{ marginBottom: 8 }}><HeatLegend /></div>
        <Context q="Does the framework's own diagnosis agree that the shortcut is weaker?"
          take={<>Compare the rows: each cell is how often that edit still breaks the model on the HANS-derived test suite. {best ? <>Biggest drop for {ARM_LABEL[best]}: <b>{biggestDrop(A, best, fams)}</b>.</> : ""}</>} />
        <div style={{ overflowX: "auto" }}>
          <table className="heat">
            <thead><tr><Th text="The version of the model.">Model</Th>{fams.map(f => <th key={f} className="num">{nice(f)}</th>)}</tr></thead>
            <tbody>{arms.map(a => <tr key={a}><td className="small"><b>{ARM_LABEL[a]}</b></td>{fams.map(f => { const v = A[a].family_failure?.hans?.[f]; return <td key={f} className="cell" style={heat(v)}>{pct(v, 0)}</td>; })}</tr>)}</tbody>
          </table>
        </div>
        <Fig n="2">Failure rate per edit type on the same validated HANS tests used in the main study. Darker = fails more.</Fig>
        {cats.length > 0 && <>
          <h4 style={{ marginTop: 18, fontSize: 14 }}>Which shortcut does the diagnosis name? (failures per model)</h4>
          <table>
            <thead><tr><Th k="diagnosis">Diagnosed shortcut</Th>{arms.map(a => <Th key={a} num text={ARM_TIP[a]}>{ARM_LABEL[a]}</Th>)}</tr></thead>
            <tbody>{cats.map(k => <tr key={k}><td className="small">{nice(k)}</td>{arms.map(a => <td key={a} className="num">{Math.round(A[a].hans_categories?.[k] ?? 0)}</td>)}</tr>)}</tbody>
          </table>
        </>}
      </div>

      {curves.length > 0 && <div className="panel">
        <h3>Training</h3>
        <Plain>"Loss" measures how wrong the model is on its training examples; it should fall as training goes on. A steadily falling line means training worked normally.</Plain>
        <Curves series={curves} xLabel="training step" yLabel="loss" height={220} />
        <Fig n="3">Training loss, seed 0. Product-of-experts loss is measured on the combined model, so it sits lower by design and is not comparable in level with the others.</Fig>
      </div>}
      <p className="small muted">Fine-tuned checkpoints are listed on the <Link to="/models">Models</Link> page and can be picked in Experiments and the Playground.</p>
      {d.data && null}
    </>
  );
}

function biggestDrop(A: any, arm: string, fams: string[]) {
  const drops = fams.map(f => [f, (A.baseline?.family_failure?.hans?.[f] ?? 0) - (A[arm]?.family_failure?.hans?.[f] ?? 0)] as [string, number]).sort((a, b) => b[1] - a[1]);
  return drops[0] ? `${nice(drops[0][0])}, ${pct(A.baseline.family_failure.hans[drops[0][0]], 0)} → ${pct(A[arm].family_failure.hans[drops[0][0]], 0)}` : "—";
}

function Data({ d }: { d: any }) {
  const cf = d.data.counterfactuals, bias = d.data.bias_model;
  const topBias = Object.entries(bias.features.entailment as Record<string, number>).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 4);
  return (
    <section className="split">
      <div className="panel">
        <h3>The counterfactual training data</h3>
        <Plain>The "tricky examples" used for the second method. The platform made them itself, with the same edits it uses for testing, applied to <i>training</i> sentences (never test sentences), and kept only those that passed every quality check.</Plain>
        <p className="small">Generated by the framework's own edits from {cf.source_pairs.toLocaleString()} MNLI <i>training</i> pairs and accepted by the same validator that accepts test cases. {cf.used_in_cad.toLocaleString()} were used ({Math.round(cf.share_of_cad_training * 100)}% of the counterfactual arm's training).</p>
        <table>
          <thead><tr><Th k="edit">Edit</Th><Th num text="Edited examples that passed every quality check.">accepted</Th><Th num text="How many were used (capped per edit so no single type dominates).">kept</Th></tr></thead>
          <tbody>{Object.entries(cf.families).map(([f, v]: any) => <tr key={f}><td className="small">{nice(f)}</td><td className="num">{v.accepted}</td><td className="num">{v.kept}</td></tr>)}</tbody>
        </table>
        <Guide title="Show examples">
          <ul className="small" style={{ paddingLeft: 18 }}>{cf.examples.slice(0, 8).map((e: any, i: number) => (
            <li key={i} style={{ marginBottom: 6 }}><span className="muted">{nice(e.source)}:</span> {e.premise.length > 140 ? e.premise.slice(0, 140) + "…" : e.premise} <b>⇒</b> {e.hypothesis} <span className="badge">{e.labels.join(" or ")}</span></li>))}</ul>
        </Guide>
        <p className="figcap">Role reversal and subsequence rarely fit natural sentences, so they contribute little; the constituent edit ("Someone claimed that …") supplies most of the "all words overlap, yet not entailed" examples. HANS-style labels allow neutral <i>or</i> contradiction; the loss never forces a choice between them.</p>
      </div>
      <div className="panel">
        <h3>The shortcut-only model</h3>
        <Plain>A deliberately simple model that only looks at surface clues, like counting shared words. It does better than guessing on ordinary questions (the clues often work) but no better than guessing on trick questions. The third method trains the real model next to it, so the real model learns most from the examples this one gets wrong.</Plain>
        <p className="small">A logistic regression that sees only shortcut cues (word overlap, contiguity, negation words, length), trained on a separate MNLI slice. It is the "expert" the product-of-experts method trains against.</p>
        <div className="figures" style={{ gridTemplateColumns: "repeat(2, minmax(0, 1fr))", marginBottom: 10 }}>
          <div className="stat"><div className="l">Accuracy on MNLI dev</div><div className="v">{pct(bias.accuracy_mnli_dev.accuracy, 0)}</div><div className="s">chance 33%: the cues carry real signal</div></div>
          <div className="stat"><div className="l">Accuracy on HANS</div><div className="v hot">{pct(bias.accuracy_hans.accuracy, 0)}</div><div className="s">chance 50%: HANS defeats the cues</div></div>
        </div>
        <p className="small">Strongest cues for <i>entailment</i>: {topBias.map(([k, v]) => `${nice(k)} (${v > 0 ? "+" : ""}${v})`).join(", ")}.</p>
      </div>
    </section>
  );
}
