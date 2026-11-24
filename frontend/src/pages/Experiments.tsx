import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, Experiment } from "../api";
import { DepArcFigure, Guide, PageHead, Pipeline } from "../components";

const POLICIES: [string, string, string][] = [
  ["ucb", "UCB bandit (adaptive)", "Learns which edits find failures and uses them more."],
  ["linucb", "LinUCB contextual bandit", "Like UCB, but also looks at each sentence first."],
  ["random", "Random selection", "Random edit each time. The baseline."],
  ["fixed", "Fixed template order", "Same order every time."],
  ["exhaustive", "Exhaustive (CheckList-style)", "Tries every edit. Ignores the budget."],
];

const VALIDATION: [string, string, string][] = [
  ["full", "Full", "All checks. Recommended."],
  ["strict", "Strict", "Full + judge model can reject edits."],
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
        aside="We make small, controlled edits to sentences and check if the model's answer changes the right way.">
        <Pipeline />
      </PageHead>

      <section className="split">
        <div className="panel">
          <h3>What gets tested: five linguistic interventions</h3>
          <p className="muted small lead">Highlighted words are the edit. Click one for details.</p>
          <div className="families">
            {FAMILIES.map(fm => (
              <details key={fm.name} className="fam">
                <summary><span className="name">{fm.name.replace(/_/g, " ")}</span><span className="ex">{fm.ex}</span><span className={`badge ${fm.type === "directional" ? "b-dir" : "b-inv"}`}>{fm.type}</span></summary>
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
          <div className="arc-fig"><DepArcFigure /></div>
          <p className="small">Same words, roles swapped. Correct answer: <i>non-entailment</i>.</p>
          <Guide title="Key terms">
            <dl className="terms">
              <dt>Premise / hypothesis</dt><dd>The two sentences being compared.</dd>
              <dt>Shortcut</dt><dd>A surface trick, like matching words.</dd>
              <dt>Validated failure</dt><dd>A wrong answer on a checked edit.</dd>
              <dt>Query</dt><dd>One call to the model.</dd>
            </dl>
          </Guide>
        </div>
      </section>

      <div className="panel">
        <h3>Set up an experiment</h3>
        <p className="muted small lead">Pick data, models and settings. Runs in the background.</p>
        <div className="form-grid">
          <div className="field"><label>Name</label><input value={f.name} onChange={e => setF({ ...f, name: e.target.value })} />
            </div>
          <div className="field"><label>Dataset</label>
            <select value={f.dataset} onChange={e => setF({ ...f, dataset: e.target.value })}>
              {datasets.filter(d => d.task === "nli").map(d => <option key={d.name} value={d.name}>{d.name}{d.prepared ? ` (${d.n} pairs)` : " (will download)"}</option>)}
            </select><p className="help">{ds(f.dataset)}</p></div>
          <div className="field"><label>Selection policy</label>
            <select value={f.policy} onChange={e => setF({ ...f, policy: e.target.value })}>
              {POLICIES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
            </select><p className="help">{pol?.[2]}</p></div>
          <div className="field"><label>Validation</label>
            <select value={f.validation} onChange={e => setF({ ...f, validation: e.target.value })}>
              {VALIDATION.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
            </select><p className="help">{val?.[2]}</p></div>
          <div className="field"><label>Original samples</label><input type="number" value={f.n_samples} onChange={e => setF({ ...f, n_samples: e.target.value })} />
            <p className="help">Sentence pairs to test.</p></div>
          <div className="field"><label>Target-query budget</label><input type="number" value={f.budget} onChange={e => setF({ ...f, budget: e.target.value })} />
            <p className="help">Max model calls.</p></div>
          <div className="field"><label>Queries per sample</label><input type="number" value={f.per_sample_budget} onChange={e => setF({ ...f, per_sample_budget: e.target.value })} />
            <p className="help">Edits per pair.</p></div>
          <div className="field"><label>Seed</label><input type="number" value={f.seed} onChange={e => setF({ ...f, seed: e.target.value })} />
            <p className="help">Same seed, same result.</p></div>
        </div>
        <div className="field" style={{ marginTop: 18 }}><label>Target models</label>
          <div className="checks">{models.map(m => <label key={m.name}><input type="checkbox" checked={f.models.includes(m.name)} onChange={() => toggle("models", m.name)} />{m.name} <span className="muted small">{m.params || m.family}</span></label>)}</div>
          <p className="help">BERT models of growing size. "Synthetic" ones have a known shortcut.</p></div>
        <div className="field" style={{ marginTop: 14 }}><label>Intervention families</label>
          <div className="checks">{ivs.map(i => <label key={i.name} title={i.description}><input type="checkbox" checked={f.interventions.includes(i.name)} onChange={() => toggle("interventions", i.name)} />{i.name.replace(/_/g, " ")} <span className="muted small">{i.test_type}</span></label>)}</div>
          </div>
        <div className="row" style={{ marginTop: 20 }}>
          <button className="primary" disabled={busy || !f.models.length || !f.interventions.length} onClick={submit}>Start experiment</button>
          <span className="muted small">{f.models.length} model(s) · {f.interventions.length} families · up to {f.budget} queries per model</span>
          {err && <span className="err">{err}</span>}
        </div>
      </div>

      <div className="panel">
        <h3>Runs</h3>
        <p className="muted small lead">Click a run to see its results.</p>
        <table>
          <thead><tr><th>Run</th><th>Status</th><th>Dataset</th><th>Models</th><th>Policy</th><th className="num">Budget</th><th>Progress</th></tr></thead>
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
    </div>
  );
}
