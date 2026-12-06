import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, Experiment } from "../api";
import { DepArcFigure, Glossary, Guide, Info, NextStep, PageHead, Pipeline, Plain, Term, Th } from "../components";

const POLICIES: [string, string, string][] = [
  ["ucb", "UCB bandit (adaptive)", "Learns which edits find failures and uses them more."],
  ["linucb", "LinUCB contextual bandit", "Like UCB, but also looks at each sentence first."],
  ["thompson", "Thompson sampling", "Samples each edit's chance of a failure and picks the best draw."],
  ["sw_ucb", "Sliding-window UCB", "Like UCB, but forgets old results as failures dry up."],
  ["random", "Random selection", "Random edit each time. The baseline."],
  ["fixed", "Fixed template order", "Same order every time."],
  ["exhaustive", "Exhaustive (CheckList-style)", "Tries every edit. Ignores the budget."],
];

const VALIDATION: [string, string, string][] = [
  ["full", "Full", "All checks. Recommended."],
  ["strict", "Strict", "Full + the 3-model judge ensemble can reject edits it disagrees with."],
  ["rules_only", "Rules only", "Grammar checks only."],
  ["none", "None", "No checks. For comparison only."],
];

// Each family: worked example (bold = the edit), the linguistic concept, the label rule, what a failure means.
const FAMILIES: { name: string; ex: JSX.Element; concept: string; rule: string; failure: string; type: string }[] = [
  { name: "role_reversal", type: "directional", ex: <>The doctor paid the lawyer → <b>The lawyer paid the doctor</b></>,
    concept: "Swap subject and object. Same words, new meaning.",
    rule: "Answer should change to non-entailment.",
    failure: "Model matches words, not who did what." },
  { name: "negation", type: "directional", ex: <>The judge saw the actor → The judge <b>did not see</b> the actor</>,
    concept: "Add \"not\" to the hypothesis.",
    rule: "Answer should change to contradiction.",
    failure: "Model ignores \"not\"." },
  { name: "distractor", type: "invariance", ex: <>… the actor. <b>The weather report mentioned light rain.</b></>,
    concept: "Add an unrelated sentence.",
    rule: "Answer should stay the same.",
    failure: "Irrelevant text changes the answer." },
  { name: "entity_substitution", type: "invariance", ex: <><b>Maria</b> thanked the senator → <b>Kenji</b> thanked the senator</>,
    concept: "Rename a person everywhere.",
    rule: "Answer should stay the same.",
    failure: "The name changes the answer." },
  { name: "passivization", type: "invariance", ex: <>The doctor paid the lawyer → <b>The lawyer was paid by the doctor</b></>,
    concept: "Active to passive voice. Same meaning.",
    rule: "Answer should stay the same.",
    failure: "Model depends on word order." },
  { name: "subsequence", type: "MFT", ex: <>The doctor near the lawyer danced → <b>The lawyer danced</b></>,
    concept: "Cut a word sequence out of the premise.",
    rule: "Answer should be non-entailment.",
    failure: "Model treats any substring as true." },
  { name: "constituent", type: "directional", ex: <><b>It is possible that</b> the judge saw the actor</>,
    concept: "Put the premise under \"possible\" or \"claimed\".",
    rule: "Answer should no longer be entailment.",
    failure: "Model ignores words that remove certainty." },
  { name: "hypernym", type: "MFT", ex: <>A man played a guitar → A man played <b>an instrument</b></>,
    concept: "Swap a word for a more general one.",
    rule: "Specific → general: entailment. General → specific: not.",
    failure: "Model ignores which way the is-a link goes." },
];

export default function Experiments() {
  const [exps, setExps] = useState<Experiment[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [ivs, setIvs] = useState<any[]>([]);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const nav = useNavigate();
  const [f, setF] = useState<any>({
    name: "hans-ucb", dataset: "hans", models: ["bert-small-mnli"], interventions: [],
    policy: "ucb", n_samples: 200, budget: 200, per_sample_budget: 2, seed: 0, validation: "full",
  });

  const load = () => api.experiments().then(setExps).catch(e => setErr(String(e)));
  useEffect(() => {
    load();
    api.datasets().then(setDatasets);
    api.models().then(setModels);
    api.interventions().then(x => { setIvs(x); setF((o: any) => ({ ...o, interventions: x.map((i: any) => i.name) })); });
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, []);

  const toggle = (key: string, v: string) =>
    setF((o: any) => ({ ...o, [key]: o[key].includes(v) ? o[key].filter((x: string) => x !== v) : [...o[key], v] }));

  const submit = async () => {
    setBusy(true); setErr("");
    try {
      const r = await api.create({ ...f, n_samples: Number(f.n_samples), budget: Number(f.budget), per_sample_budget: Number(f.per_sample_budget), seed: Number(f.seed) });
      nav(`/experiments/${r.id}`);
    } catch (e) { setErr(String(e)); } finally { setBusy(false); }
  };

  const pol = POLICIES.find(p => p[0] === f.policy);
  const val = VALIDATION.find(v => v[0] === f.validation);
  const ds = (d: string) => d === "hans" ? "Sentences built to trick word-matching."
    : d === "mnli" ? "Natural sentences, like the training data."
    : d === "anli_r1" ? "Hard pairs written to fool models." : "Custom dataset.";

  return (
    <div className="reveal">
      <PageHead eyebrow="Experiments" title="Are NLI models right for the right reasons?"
        aside={<>A model can score well on a benchmark by using <Term t="shortcut">shortcuts</Term> instead of understanding. We make small, controlled edits to sentence pairs where we know how the correct answer should change, and check whether the model's answer changes the same way.</>}>
        <Pipeline />
        <ol className="steps" aria-label="How to use this dashboard">
          <li><a href="#setup">Run an experiment</a><span>Pick models, data and edits on this page.</span></li>
          <li><Link to="/compare">Compare models</Link><span>See where each model breaks, side by side.</span></li>
          <li><Link to="/robustness">Pool all runs</Link><span>One matrix across every finished run.</span></li>
          <li><Link to="/playground">Test one pair</Link><span>Not sure what an edit does? Try a single sentence first.</span></li>
        </ol>
      </PageHead>

      <section className="split">
        <div className="panel">
          <h3>What gets tested: eight linguistic interventions</h3>
          <Plain>Eight kinds of small edit, each testing one skill. Some edits should leave the answer unchanged (a careful reader would not be thrown by them); others should change it in a specific way. Click any edit to see an example, the rule for the correct answer, and what it means when a model gets it wrong.</Plain>
          <p className="muted small lead">Highlighted words are the edit. Click one for details. The badge says what kind of test it is: <Term t="invariance test">invariance</Term> (answer must stay), <Term t="directional test">directional</Term> (answer must change) or <Term t="MFT">MFT</Term> (a new pair with a known answer). The first five come from CheckList; subsequence and constituent mirror the other two HANS heuristics; hypernym tests word meaning.</p>
          <div className="families">
            {FAMILIES.map(fm => (
              <details key={fm.name} className="fam">
                <summary><span className="name">{fm.name.replace(/_/g, " ")}</span><span className="ex">{fm.ex}</span><span className={`badge ${fm.type !== "invariance" ? "b-dir" : "b-inv"}`}>{fm.type}</span></summary>
                <dl>
                  <dt>Linguistics</dt><dd>{fm.concept}</dd>
                  <dt>Label rule</dt><dd>{fm.rule}</dd>
                  <dt>A failure means</dt><dd>{fm.failure}</dd>
                </dl>
              </details>
            ))}
          </div>
          
        </div>
        <div className="panel">
          <h3>Example: a role reversal, as the parser sees it</h3>
          <Plain>The platform first works out the grammar of a sentence: who does the action (the subject) and who receives it (the object). The arcs show those links. Swapping them keeps every word but reverses the meaning, which is exactly what a word-matching model cannot notice.</Plain>
          <div className="arc-fig"><DepArcFigure /></div>
          <p className="small">Same words, roles swapped. Correct answer: <i>non-entailment</i>. A model that only checks whether the words match will still say <i>entailment</i>, which exposes the shortcut.</p>
          <Guide title="Why every edit is checked before it counts">
            <p className="small">An automatic edit can break grammar or change the meaning in a way the label rule doesn't expect. If those broken edits were counted, the model would be blamed for our mistakes. Each edit is checked by grammar and edit rules, then by a <Term t="judge ensemble" /> of three NLI models whose votes are weighted by how accurate each judge was on held-out data. Only edits that pass become tests; a wrong answer on one is a <Term t="validated failure" />.</p>
          </Guide>
          <Glossary only={["premise / hypothesis", "entailment", "non-entailment", "shortcut", "HANS", "MNLI", "ANLI", "query", "discovery efficiency", "bandit"]} title="Key terms" />
        </div>
      </section>

      <div className="panel">
        <h3 id="setup">Set up an experiment</h3>
        <Plain>
          <p>An experiment tests one or more models on many sentence pairs at once, instead of one pair as in the Playground. You choose which pairs (the dataset), how many questions each model may be asked (the budget), and the strategy for choosing which edit to try next (the policy).</p>
          <p>The default settings are a sensible first run: 200 tricky HANS pairs, one small model, a smart strategy. Press <b>Start experiment</b> and you will be taken to its results.</p>
        </Plain>
        <p className="muted small lead">Pick data, models and settings. Runs in the background; a small run (200 pairs, one model) takes about a minute. To reproduce the published study use <code>python -m research.cli study</code> instead.</p>
        <div className="form-grid">
          <div className="field"><label>Name <Info text="Any label so you can find this run again later." /></label><input value={f.name} onChange={e => setF({ ...f, name: e.target.value })} />
            </div>
          <div className="field"><label>Dataset <Info k="dataset" /></label>
            <select value={f.dataset} onChange={e => setF({ ...f, dataset: e.target.value })}>
              {datasets.filter(d => d.task === "nli").map(d => <option key={d.name} value={d.name}>{d.name}{d.prepared ? ` (${d.n} pairs)` : " (will download)"}</option>)}
            </select><p className="help">{ds(f.dataset)}</p></div>
          <div className="field"><label>Selection policy <Info text="The strategy for picking which edit to try next on each sentence pair. Smart strategies learn which edits tend to expose mistakes and use them more, so they find more problems with the same number of questions. Random is the simple baseline they are compared with." /></label>
            <select value={f.policy} onChange={e => setF({ ...f, policy: e.target.value })}>
              {POLICIES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
            </select><p className="help">{pol?.[2]}</p></div>
          <div className="field"><label>Validation <Info k="validation" /></label>
            <select value={f.validation} onChange={e => setF({ ...f, validation: e.target.value })}>
              {VALIDATION.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
            </select><p className="help">{val?.[2]}</p></div>
          <div className="field"><label>Original samples <Info text="How many sentence pairs from the dataset to start from. More pairs give more reliable numbers but take longer." /></label><input type="number" value={f.n_samples} onChange={e => setF({ ...f, n_samples: e.target.value })} />
            <p className="help">Sentence pairs to test.</p></div>
          <div className="field"><label>Target-query budget <Info k="budget" /></label><input type="number" value={f.budget} onChange={e => setF({ ...f, budget: e.target.value })} />
            <p className="help">Max calls to each target model. Policies compete on this.</p></div>
          <div className="field"><label>Queries per sample <Info text="How many different edits may be tried on the same sentence pair. With 2, each pair gets at most two edits." /></label><input type="number" value={f.per_sample_budget} onChange={e => setF({ ...f, per_sample_budget: e.target.value })} />
            <p className="help">How many edits the policy may try on each pair.</p></div>
          <div className="field"><label>Seed <Info k="seed" /></label><input type="number" value={f.seed} onChange={e => setF({ ...f, seed: e.target.value })} />
            <p className="help">Same seed, same result.</p></div>
        </div>
        <div className="field" style={{ marginTop: 18 }}><label>Target models <Info k="target model" /></label>
          <div className="checks">{models.map(m => <label key={m.name}><input type="checkbox" checked={f.models.includes(m.name)} onChange={() => toggle("models", m.name)} />{m.name} <span className="muted small">{m.params || m.family}</span></label>)}</div>
          <p className="help">Older BERT-family models of growing size, plus modern DeBERTa-v3, RoBERTa-large and BART-large. "Synthetic" models are hand-written rules with one known shortcut, used to check the diagnosis is right.</p></div>
        <div className="field" style={{ marginTop: 14 }}><label>Intervention families <Info k="intervention" /></label>
          <div className="checks">{ivs.map(i => <label key={i.name} title={i.description}><input type="checkbox" checked={f.interventions.includes(i.name)} onChange={() => toggle("interventions", i.name)} />{i.name.replace(/_/g, " ")} <span className="muted small">{i.test_type}</span></label>)}</div>
          <p className="help">Edit types the policy may choose from. Not every edit fits every sentence (e.g. passive voice needs a transitive verb).</p></div>
        <div className="row" style={{ marginTop: 20 }}>
          <button className="primary" disabled={busy || !f.models.length || !f.interventions.length} onClick={submit}>Start experiment</button>
          <span className="muted small">{f.models.length} model(s) · {f.interventions.length} families · up to {f.budget} queries per model</span>
          {err && <span className="err">{err}</span>}
        </div>
      </div>

      <div className="panel">
        <h3>Runs</h3>
        <p className="muted small lead">Click a run to see its results. "Failures" counts only <Term t="validated failure">validated failures</Term>.</p>
        <Plain>Every experiment anyone has started, newest first. "done" runs have results; "running" ones update every few seconds.</Plain>
        <table>
          <thead><tr><Th text="The run's name and its unique ID.">Run</Th><Th text="queued: waiting; running: in progress; done: results ready; failed or cancelled: stopped early.">Status</Th><Th k="dataset">Dataset</Th><Th k="target model">Models</Th><Th k="policy">Policy</Th><Th k="budget" num>Budget</Th><Th text="What the run is doing now, how many questions it has asked so far, and how many distinct mistakes it has found.">Progress</Th></tr></thead>
          <tbody>
            {exps.map(e => (
              <tr key={e.id} className="click" onClick={() => nav(`/experiments/${e.id}`)}>
                <td><Link to={`/experiments/${e.id}`}><b>{e.name}</b></Link><div className="muted small mono">{e.id}</div></td>
                <td><span className={`badge b-${e.status}`}>{e.status}</span></td>
                <td>{e.config.dataset}</td>
                <td className="small">{e.config.models.join(", ")}</td>
                <td>{e.config.policy}</td>
                <td className="num">{e.config.budget}</td>
                <td className="small muted">{e.progress?.phase}{e.progress?.target_queries !== undefined ? ` · ${e.progress.target_queries} queries · ${e.progress.unique_failures} failures` : ""}</td>
              </tr>
            ))}
            {!exps.length && <tr><td colSpan={7} className="muted">No experiments yet. Start one above.</td></tr>}
          </tbody>
        </table>
      </div>
      <NextStep to="/compare" label="Model comparison" why="Once a run finishes, put models side by side to see which edits break which model." />
    </div>
  );
}
