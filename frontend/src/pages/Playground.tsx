import { Fragment, useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api, pct } from "../api";
import { CATEGORY_PLAIN, Context, EDIT_PLAIN, Diff, Guide, Info, NextStep, PageHead, Plain, Term, Th, Tip, WordHeat, inWords } from "../components";

const PRESETS: { label: string; p: string; h: string; g: string }[] = [
  { label: "Who did what", p: "The doctor near the lawyer saw the actor.", h: "The doctor saw the actor.", g: "entailment" },
  { label: "Subsequence trap", p: "The doctor near the lawyer saw the actor.", h: "The lawyer saw the actor.", g: "non_entailment" },
  { label: "Natural sentence", p: "A man is playing a guitar on stage in front of a large crowd.", h: "A man is playing an instrument.", g: "entailment" },
  { label: "Negation", p: "The senator thanked the judge after the hearing.", h: "The senator thanked the judge.", g: "entailment" },
  { label: "Neutral pair", p: "Maria visited the museum on Sunday.", h: "Maria enjoyed the museum.", g: "neutral" },
];
const GOLD: [string, string][] = [
  ["entailment", "Entailment: the premise guarantees it"], ["neutral", "Neutral: the premise doesn't decide it"],
  ["contradiction", "Contradiction: the premise rules it out"], ["non_entailment", "Not entailment (HANS-style: neutral or contradiction)"],
];
const LBL: Record<string, string> = { entailment: "var(--good)", neutral: "var(--warn)", contradiction: "var(--bad)" };
const lab = (x?: string) => (x ?? "").replace(/_/g, " ");

export default function Playground() {
  const [params] = useSearchParams();
  const [models, setModels] = useState<any[]>([]);
  const [f, setF] = useState({
    premise: params.get("p") ?? PRESETS[0].p, hypothesis: params.get("h") ?? PRESETS[0].h, gold: params.get("g") ?? PRESETS[0].g, validation: "full",
    models: params.get("model") ? [params.get("model") as string] : ["bert-small-mnli", "deberta-v3-base-nli"] });
  const [res, setRes] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [t0, setT0] = useState(0);
  const [now, setNow] = useState(0);
  useEffect(() => { api.models().then(setModels); }, []);
  useEffect(() => { if (!busy) return; const t = setInterval(() => setNow(Date.now()), 500); return () => clearInterval(t); }, [busy]);

  const toggle = (m: string) => setF(o => ({ ...o, models: o.models.includes(m) ? o.models.filter(x => x !== m) : o.models.length >= 3 ? o.models : [...o.models, m] }));
  const run = async () => {
    setBusy(true); setErr(""); setT0(Date.now()); setNow(Date.now());
    try { setRes(await api.playground(f)); } catch (e: any) { setErr(String(e.message ?? e)); } finally { setBusy(false); }
  };
  const load = async (d: string) => { const x = await api.example(d); setF(o => ({ ...o, premise: x.premise, hypothesis: x.hypothesis, gold: x.gold })); };
  const groups: [string, (m: any) => boolean, string][] = [
    ["Real models", m => m.role === "target" && !m.finetuned, "Published AI models downloaded as they are. The number is their size (millions of internal settings); bigger is usually stronger."],
    ["Fine-tuned (Fix & re-test)", m => !!m.finetuned, "Versions of a real model that this platform retrained to remove a shortcut. Compare one with its original to see what the retraining changed."],
    ["Synthetic (known shortcut)", m => m.role === "synthetic", "Not AI: simple hand-written rules that each use one shortcut on purpose. Useful as a reference: if a real model behaves like one of these, it is probably using the same shortcut."]];

  return (
    <div className="reveal">
      <PageHead eyebrow="Playground" title="Put one sentence pair under the microscope"
        aside={<>Write a premise and a hypothesis and say what the correct answer is. The platform applies all eight edits, checks each one, asks up to three models, explains which words each answer leaned on, and names the shortcut behind every failure.</>} />

      <div className="panel">
        <Plain>
          <p>Type two sentences. The <Term t="premise">first</Term> is a fact; the <Term t="hypothesis">second</Term> is a claim. Choose whether the fact <b>guarantees</b> the claim (entailment), <b>rules it out</b> (contradiction) or <b>leaves it open</b> (neutral). Then pick up to three models and press Analyse.</p>
          <p>Not sure what to type? Click one of the examples. "Subsequence trap" is the classic case where many models are fooled.</p>
        </Plain>
        <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start" }}>
          <div className="chips"><span className="small muted" style={{ alignSelf: "center" }}>Examples:</span>
            {PRESETS.map(x => <button key={x.label} onClick={() => setF(o => ({ ...o, premise: x.p, hypothesis: x.h, gold: x.g }))}>{x.label}</button>)}</div>
          <div className="chips"><span className="small muted" style={{ alignSelf: "center" }}>Random pair from:<Info text="Pick a real pair from one of the test datasets. HANS pairs are built to trap shortcuts; MNLI pairs are ordinary; ANLI pairs were written to fool strong models." /></span>
            {["hans", "mnli", "anli_r1"].map(d => <button key={d} onClick={() => load(d)}>{d.toUpperCase().replace("_", " ")}</button>)}</div>
        </div>
        <div className="grid g2" style={{ marginTop: 14 }}>
          <div className="field"><label>Premise <Info k="premise" /></label><textarea value={f.premise} onChange={e => setF({ ...f, premise: e.target.value })} /></div>
          <div className="field"><label>Hypothesis <Info k="hypothesis" /></label><textarea value={f.hypothesis} onChange={e => setF({ ...f, hypothesis: e.target.value })} /></div>
        </div>
        <div className="form-grid" style={{ marginTop: 14, gridTemplateColumns: "repeat(2, minmax(0, 1fr))" }}>
          <div className="field"><label>Correct answer <Info k="gold label" /></label>
            <select value={f.gold} onChange={e => setF({ ...f, gold: e.target.value })}>{GOLD.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>
            <p className="help">The edits need it to work out their own correct answers: e.g. adding "not" to a guaranteed claim makes it a contradiction.</p></div>
          <div className="field"><label>Validation <Info k="validation" /></label>
            <select value={f.validation} onChange={e => setF({ ...f, validation: e.target.value })}>
              <option value="full">Full: rules + fluency + meaning + judge ensemble</option><option value="rules_only">Rules only (fast)</option></select>
            <p className="help">Full is what experiments use: three independent AI judges double-check every edit. The first full run loads them (about a minute).</p></div>
        </div>
        <div className="field" style={{ marginTop: 14 }}><label>Models to test (up to 3)</label>
          {groups.map(([g, pred, tip]) => { const ms = models.filter(pred); return ms.length ? (
            <div key={g} style={{ marginBottom: 8 }}><div className="small muted" style={{ marginBottom: 4 }}>{g}<Info text={tip} /></div>
              <div className="checks">{ms.map(m => <label key={m.name}><input type="checkbox" checked={f.models.includes(m.name)} onChange={() => toggle(m.name)} />{m.name} <span className="muted small">{m.params || m.family}</span></label>)}</div></div>) : null; })}
        </div>
        <div className="row" style={{ marginTop: 14 }}>
          <button className="primary" disabled={busy || !f.models.length || !f.premise.trim() || !f.hypothesis.trim()} onClick={run}>{busy ? "Analysing…" : "Analyse this pair"}</button>
          {busy && <span className="small muted">{Math.round((now - t0) / 1000)} s · making edits, checking them, asking {f.models.length} model(s), measuring which words they rely on</span>}
          {err && <span className="err small">{err}</span>}
        </div>
      </div>

      {res && <Result r={res} />}
      {!res && !busy && <Guide title="What you will see" open>
        <ul className="small" style={{ margin: 0, paddingLeft: 18, lineHeight: 1.7 }}>
          <li><b>Each model's answer</b> on your pair, how sure it was, and <b>why</b>: every word shaded by how much the answer depended on it.</li>
          <li><b>A shortcut check</b>: which tempting surface patterns your pair contains, and what a model that relies on them would answer.</li>
          <li><b>Eight edits</b> of your pair, the answer each should get, and each model's answer. A red ✗ is a <Term t="validated failure" />; click the row to read, in plain words, which shortcut caused it.</li>
        </ul>
      </Guide>}
      <NextStep to="/experiments" label="Scale it up" why="One pair is an anecdote. An experiment runs hundreds of pairs under a query budget and gives failure rates with confidence intervals." />
    </div>
  );
}

function Probs({ p }: { p: Record<string, number> }) {
  return (
    <div>
      <div className="probbar">{["entailment", "neutral", "contradiction"].map(k => <span key={k} style={{ width: `${(p?.[k] ?? 0) * 100}%`, background: LBL[k] }} title={`${k} ${pct(p?.[k])}`} />)}</div>
      <div className="legend-inline">{["entailment", "neutral", "contradiction"].map(k => <span key={k}><i style={{ background: LBL[k] }} />{k} {pct(p?.[k], 0)}</span>)}</div>
    </div>
  );
}

function Result({ r }: { r: any }) {
  const models = Object.keys(r.models);
  const tested = r.edits.filter((e: any) => e.candidate);
  const accepted = tested.filter((e: any) => e.validation?.state === "accepted");
  // Rank by failures, then by being right on the original pair; only name a winner if it is strictly ahead.
  const score = (m: string) => r.models[m].summary.failures + (r.models[m].original.correct ? 0 : 0.5);
  const ranked = [...models].sort((a, b) => score(a) - score(b));
  const best = ranked.length > 1 && score(ranked[0]) < score(ranked[1]) ? ranked[0] : null;
  const gold = lab(r.sample.gold_label);
  return (
    <>
      <Context q="Does each model get this pair right for the right reason?"
        take={<>{models.map((m, i) => <Fragment key={m}>{i > 0 && "; "}<b>{m}</b> {r.models[m].original.correct ? "answers correctly" : "is already wrong"} and fails <b>{r.models[m].summary.failures}</b> of {r.models[m].summary.tested} valid edits</Fragment>)}. {accepted.length} of 8 edits applied and passed validation{models.length > 1 ? (best ? `; ${best} is the most robust here` : "; no model is clearly more robust on this pair") : ""}.</>} />
      <Plain>
        <p>Being right on your pair is not enough: a model can be right for the wrong reason. So the platform also checks <b>which words</b> each answer depended on (below), and whether the model stays right when the pair is edited (the table further down).</p>
      </Plain>

      <div className="grid" style={{ gridTemplateColumns: `repeat(${models.length}, minmax(0, 1fr))` }}>
        {models.map(m => { const o = r.models[m].original, x = o.explanation; return (
          <div key={m} className="panel">
            <h3>{m}</h3>
            <div className="small">On your pair it says <b>{lab(o.label)}</b> {o.correct ? <span className="badge b-ok">correct</span> : <span className="badge b-fail">wrong</span>} <span className="muted">(correct answer: {gold})</span></div>
            <Probs p={o.probs} />
            <p className="figcap" style={{ marginTop: 4 }}>How sure the model is about each answer <Info k="probability" />. It picks the biggest.</p>
            {x && <div className="why">
              <span className="k">Why this answer? <Info text="Each word was removed in turn and the model asked again. Darker words are the ones whose removal shook its confidence most, so the answer leaned on them. This shows what the answer depended on, not the model's inner reasoning." /></span>
              <p style={{ margin: "0 0 8px" }}>{o.why}</p>
              <div className="small"><span className="muted">Premise: </span><WordHeat words={x.words} side="p" max={x.max_drop} /></div>
              <div className="small"><span className="muted">Hypothesis: </span><WordHeat words={x.words} side="h" max={x.max_drop} /></div>
              <Reliance g={x.groups} />
            </div>}
            <div className="small muted" style={{ marginTop: 8 }}>{r.models[m].summary.failures} failure(s) on {r.models[m].summary.tested} validated edits</div>
          </div>); })}
      </div>

      {r.shortcut_check && <ShortcutCheck c={r.shortcut_check} gold={r.sample.gold_label} models={models} r={r} />}

      <div className="panel" style={{ marginTop: 18 }}>
        <h3>Every edit, every answer</h3>
        <Plain>
          <p>Each row changes your pair in one small, controlled way. "Should be" is the correct answer for the edited pair. A green ✓ means the model handled the edit; a red ✗ means it was fooled. <b>Click any row</b> for what the edit does, how it was checked, and, for every ✗, which shortcut caused it and which words the wrong answer leaned on.</p>
        </Plain>
        <div style={{ overflowX: "auto" }}>
          <table>
            <thead><tr><Th k="edit">Edit</Th><Th text="Your pair after the edit. Green words were added, crossed-out words removed.">Edited pair</Th>
              <Th k="label rule">Should be</Th><Th text="Whether the edit passed every quality check. Only 'accepted' edits can count as failures; 'flagged' ones are kept but marked for a human to check.">Valid?</Th>
              {models.map(m => <Th key={m} text={`${m}'s answer on the edited pair. ✓ handled it, ✗ fooled.`}>{m}</Th>)}</tr></thead>
            <tbody>{r.edits.map((e: any) => <EditRow key={e.intervention} e={e} r={r} models={models} />)}</tbody>
          </table>
        </div>
        <p className="figcap">Verdicts use the CheckList rule: on an "invariance" edit the answer must not change; on the others it must match "should be". Edits that could not be applied say why: the generator refuses rather than guess an answer.</p>
      </div>
    </>
  );
}

const GROUP_LABEL: Record<string, string> = { overlap: "shared words", hyp_new: "new words in hypothesis", prem_new: "extra premise words", negation: "negation words" };
const GROUP_TIP: Record<string, string> = {
  overlap: "Words that appear in both sentences. Heavy reliance here, on a pair where shared words are misleading, is the signature of the word-overlap shortcut.",
  hyp_new: "Words that are only in the hypothesis. These are often what actually decides the answer.",
  prem_new: "Premise words not in the hypothesis: context, or irrelevant extra material.",
  negation: "Words like 'not' or 'never'. Heavy reliance can mean the negation shortcut.",
};
function Reliance({ g }: { g: Record<string, number> }) {
  const keys = ["overlap", "hyp_new", "prem_new", "negation"];
  return (
    <div style={{ marginTop: 8 }}>
      <div className="probbar">{keys.map((k, i) => <span key={k} style={{ width: `${(g[k] ?? 0) * 100}%`, background: ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)"][i] }} />)}</div>
      <div className="legend-inline">{keys.map((k, i) => <Tip key={k} text={GROUP_TIP[k]}><span><i style={{ background: ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)"][i] }} />{GROUP_LABEL[k]} {pct(g[k], 0)}</span></Tip>)}</div>
    </div>
  );
}

function ShortcutCheck({ c, gold, models, r }: { c: any; gold: string; models: string[]; r: any }) {
  const present = c.cues.filter((x: any) => x.present);
  const misleading = present.filter((x: any) => x.would_say && !(x.would_say === gold || (gold === "non_entailment" && x.would_say !== "entailment")));
  return (
    <div className="panel" style={{ marginTop: 18 }}>
      <h3>Shortcut check <Info k="shortcut" /></h3>
      <Plain>
        <p>Some sentence pairs contain a tempting surface pattern. A model that has learned a <b>shortcut</b> answers from the pattern instead of the meaning. When the pattern points to the wrong answer, you can tell the two apart.</p>
      </Plain>
      <ul className="cues">{c.cues.map((x: any) => (
        <li key={x.cue}><span className={`dot${x.present ? " on" : ""}`} /><div>
          <b>{x.name}</b> {x.present ? <span className="badge b-fail">present</span> : <span className="badge">not present</span>}
          <div className="small">{x.fact}{x.present && x.would_say ? <> A model relying on it would answer <b>{lab(x.would_say)}</b>.</> : ""}</div>
          {x.present && <div className="small muted">{x.why}</div>}
        </div></li>))}</ul>
      <p className="small" style={{ marginTop: 12 }}>
        {misleading.length ? <><b>Verdict:</b> this pair is a trap: the {misleading.map((x: any) => x.name.toLowerCase()).join(" and the ")} point{misleading.length === 1 ? "s" : ""} to <b>{lab(misleading[0].would_say)}</b>, but the correct answer is <b>{lab(gold)}</b>. {models.map(m => r.models[m].original.correct ? `${m} resisted it` : `${m} fell for it`).join("; ")}.</>
          : present.length ? <><b>Verdict:</b> the shortcuts present happen to agree with the correct answer here, so a right answer does not prove understanding. The edits below test that.</>
          : <><b>Verdict:</b> no common shortcut cue is present, so the model has to use the meaning.</>}
      </p>
    </div>
  );
}

function EditRow({ e, r, models }: { e: any; r: any; models: string[] }) {
  const [open, setOpen] = useState(false);
  const c = e.candidate, v = e.validation;
  const name = lab(e.intervention);
  if (!c) return <tr><td><b>{name}</b><div className="muted small">{lab(e.test_type)}</div></td><td colSpan={3 + models.length} className="small muted">not applicable: {e.not_applicable}</td></tr>;
  return (
    <>
      <tr className="click" onClick={() => setOpen(!open)} title="Click for the explanation">
        <td><b>{name}</b> <span className="muted small">{open ? "▾" : "▸"}</span><div className="muted small">{lab(e.test_type)} · {c.variant}</div></td>
        <td className="sent small">{c.premise !== r.sample.premise && <div><span className="muted">P: </span><Diff a={r.sample.premise} b={c.premise} /></div>}
          <div><span className="muted">H: </span><Diff a={r.sample.hypothesis} b={c.hypothesis} /></div></td>
        <td className="small">{e.test_type === "invariance" ? <>same as before<div className="muted">({lab(c.expected_label)})</div></> : lab(c.expected_label)}</td>
        <td><span className={`badge b-${v?.state}`}>{v?.state}</span></td>
        {models.map(m => { const x = r.models[m].edits[e.intervention]; return (
          <td key={m}>{x ? <span className={`badge verdict ${x.failure ? "b-fail" : "b-ok"}`}>{x.failure ? "✗ " : "✓ "}{lab(x.pred_label)}</span> : <span className="muted small">not tested</span>}</td>); })}
      </tr>
      {open && <tr><td colSpan={4 + models.length} style={{ background: "var(--panel-2)" }}>
        <div className="pair small">
          <span className="k">In plain words</span><span>{EDIT_PLAIN[e.intervention] ?? e.description}</span>
          <span className="k">Label rule</span><span>{c.label_rule}</span>
          <span className="k">Checks</span><span>{v?.reasons?.length ? `held back: ${v.reasons.join(", ")}` : "passed every check (grammar, edit rules" + (r.validation === "full" ? ", natural wording, meaning kept, judges agree)" : ")")}{v?.checks?.judge_votes && <> · judges voted: {Object.entries(v.checks.judge_votes).map(([j, l]: any) => `${j.replace(/^judge-/, "")} → ${lab(l)}`).join(", ")}</>}</span>
          {models.map(m => { const x = r.models[m].edits[e.intervention]; if (!x) return null;
            if (!x.failure) return <Fragment key={m}><span className="k">{m}</span><span>Handled it: answered {lab(x.pred_label)}{e.test_type === "invariance" ? ", the same as before, as it should." : ", as the edit requires."}</span></Fragment>;
            const ex = x.explanation;
            return (
              <Fragment key={m}><span className="k">{m}</span><span>
                <b style={{ color: "var(--bad)" }}>Fooled.</b> It answered <b>{lab(x.pred_label)}</b> but should have answered <b>{lab(x.expected_label)}</b>.
                {x.diagnosis && <ul className="evidence">{x.diagnosis.categories.map((k: string) => <li key={k}><b>{CATEGORY_PLAIN[k] ?? lab(k)}</b></li>)}</ul>}
                {ex && <div style={{ marginTop: 6 }}><span className="muted">Words the wrong answer leaned on <Info k="word reliance" />: </span>
                  {c.premise !== r.sample.premise && <div><span className="muted">P: </span><WordHeat words={ex.words} side="p" max={ex.max_drop} /></div>}
                  <div><span className="muted">H: </span><WordHeat words={ex.words} side="h" max={ex.max_drop} /></div>
                  {ex.main_group_plain && <div className="muted">Most of its reliance ({pct(ex.groups[ex.main_group], 0)}, {inWords(ex.groups[ex.main_group])}) is on {ex.main_group_plain}.</div>}
                </div>}
                {x.diagnosis?.evidence?.length > 0 && <Guide title="Technical evidence"><ul className="evidence">{x.diagnosis.evidence.map((t: string, i: number) => <li key={i}>{t}</li>)}</ul></Guide>}
              </span></Fragment>);
          })}
        </div>
      </td></tr>}
    </>
  );
}
