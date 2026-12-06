import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, pct } from "../api";
import { Context, Fig, HeatLegend, NextStep, PageHead, Plain, Term, Th, heat } from "../components";

const SHORTCUT_TEXT: Record<string, string> = {
  lexical_overlap: "Says entailment whenever every hypothesis word appears in the premise.",
  negation_cue: "Says contradiction whenever the hypothesis contains a negation word.",
  length_context: "Changes its answer when the premise gets longer (sensitive to irrelevant context).",
  bag_of_bigrams: "Compares word pairs only, so it ignores who did what to whom.",
};

export default function Models() {
  const [cat, setCat] = useState<any[] | null>(null);
  useEffect(() => { api.catalog().then(setCat); }, []);
  if (!cat) return <p className="muted">Loading…</p>;
  const targets = cat.filter(m => m.role === "target");
  const ft = cat.filter(m => m.role === "fine-tuned");
  const judges = cat.filter(m => m.role === "validator" && m.judge);
  const legacy = cat.filter(m => m.role === "validator" && !m.judge);
  const synth = cat.filter(m => m.role === "synthetic");
  const scored = targets.filter(m => m.results?.mnli != null);
  const gap = scored.map(m => ({ m, g: (m.results.mnli ?? 0) - (m.results.hans_constituent ?? 0) })).sort((a, b) => b.g - a.g)[0];
  return (
    <div className="reveal">
      <PageHead eyebrow="Models" title="Who is being tested, and who does the checking"
        aside={<>Four kinds of model play different parts. <b>Targets</b> are the models being diagnosed. <b>Judges</b> double-check every edit and are never tested themselves. <b>Synthetic</b> models are hand-written rules with one known shortcut, used to check that the diagnosis names the right cause. <b>Fine-tuned</b> models are targets that the Fix & re-test step retrained to remove a shortcut.</>} />

      <div className="panel" id="targets">
        <h3>Target models ({targets.length})</h3>
        <Plain>
          <p>These are the AI models being tested, all publicly available. "Size" is how many millions of internal settings the model has; bigger models generally learn more. "Trained on" is which example sentences each one learned from.</p>
          <p>Read across a row: <b>MNLI</b> is its ordinary exam score. The three shaded columns are its score on trick questions built against one shortcut each (50% = guessing). A model with a high MNLI score but dark, low shaded cells is passing the ordinary exam partly by shortcut.</p>
        </Plain>
        <Context q="Does a bigger or newer model escape the shortcuts?"
          take={<>Partly. Newer models fix word overlap, but the gap between MNLI and HANS constituent accuracy stays large{gap ? <>: <b>{gap.m.name}</b> scores {pct(gap.m.results.mnli, 0)} on MNLI but {pct(gap.m.results.hans_constituent, 0)} on constituent traps</> : ""}.</>} />
        <div style={{ overflowX: "auto" }}>
          <table className="heat">
            <thead><tr><Th text="The model's name. Clicking 'try' opens it in the Playground.">Model</Th><Th text="The design the model is built on. Newer families (DeBERTa-v3) generally do better than older ones (BERT).">Family</Th><Th num text="Millions (M) of internal settings, a rough measure of capacity.">Size</Th><Th k="dataset">Trained on</Th><Th num k="MNLI">MNLI</Th><Th num k="HANS">HANS</Th><Th num k="ANLI">ANLI R1</Th>
              <Th num k="word-overlap shortcut">overlap</Th><Th num k="subsequence shortcut">subseq.</Th><Th num k="constituent shortcut">constit.</Th><th></th></tr></thead>
            <tbody>{targets.map(m => (
              <tr key={m.name}><td className="mono small">{m.name}</td><td className="small">{m.family}</td><td className="num">{m.params}</td><td className="small">{m.training_data}</td>
                <td className="num">{pct(m.results?.mnli)}</td><td className="num">{pct(m.results?.hans)}</td><td className="num">{pct(m.results?.anli_r1)}</td>
                {["lexical_overlap", "subsequence", "constituent"].map(h => { const v = m.results?.[`hans_${h}`]; return <td key={h} className="cell" style={heat(v == null ? null : 1 - v)}>{pct(v, 0)}</td>; })}
                <td><Link to={`/playground?model=${encodeURIComponent(m.name)}`} className="small">try →</Link></td></tr>))}</tbody>
          </table>
        </div>
        <div style={{ marginTop: 6 }}><HeatLegend what="fooled" /></div>
        <Fig n="1">MNLI, HANS and ANLI R1 are accuracy on the study's evaluation sets. The last three columns are accuracy on the HANS pairs where each shortcut gives the wrong answer (chance is 50%); darker = more fooled. "try →" opens the model in the Playground. Models trained on ANLI (see "Trained on") are excluded from any RQ3 test that uses ANLI.</Fig>
      </div>

      {ft.length > 0 && (
        <div className="panel" id="finetuned">
          <h3>Fine-tuned models ({ft.length})</h3>
          <Plain>Copies of the target models that this platform retrained to try to remove a shortcut, each with one method and one random starting point (seed). Compare their shaded columns with the original model's: lighter cells mean the retraining helped on that shortcut.</Plain>
          <p className="muted small lead">Produced by <Link to="/repair">Fix & re-test</Link>: a target model, trained further with one debiasing method and one seed. Scores here use the <b>full</b> 30,000-pair HANS set.</p>
          <div style={{ overflowX: "auto" }}>
            <table className="heat">
              <thead><tr><Th text="The model's name. Clicking 'try' opens it in the Playground.">Model</Th><Th k="debiasing">Method</Th><Th num k="seed">seed</Th><Th num text="How many training examples the extra training used.">examples</Th><Th num k="MNLI">MNLI</Th><Th num k="HANS">HANS</Th><Th num k="ANLI">ANLI R1</Th>
                <Th num k="word-overlap shortcut">overlap</Th><Th num k="subsequence shortcut">subseq.</Th><Th num k="constituent shortcut">constit.</Th><th></th></tr></thead>
              <tbody>{ft.map(m => (
                <tr key={m.name}><td className="mono small">{m.name}</td><td className="small">{m.finetuned?.arm_label}</td><td className="num">{m.finetuned?.seed}</td><td className="num">{m.finetuned?.n_examples?.toLocaleString()}</td>
                  <td className="num">{pct(m.results?.mnli)}</td><td className="num">{pct(m.results?.hans)}</td><td className="num">{pct(m.results?.anli_r1)}</td>
                  {["lexical_overlap", "subsequence", "constituent"].map(h => { const v = m.results?.[`hans_${h}`]; return <td key={h} className="cell" style={heat(v == null ? null : 1 - v)}>{pct(v, 0)}</td>; })}
                  <td><Link to={`/playground?model=${encodeURIComponent(m.name)}`} className="small">try →</Link></td></tr>))}</tbody>
            </table>
          </div>
        </div>
      )}

      <section className="split">
        <div className="panel" id="judges">
          <h3>Judges ({judges.length})</h3>
          <Plain>Judges check the tests, they are never tested themselves. Each is a strong model from a different source, so they are unlikely to share the same mistakes. A judge that is right more often gets a bigger say in the vote.</Plain>
          <p className="muted small lead">The <Term t="judge ensemble" />. Each vote is weighted by the judge's accuracy on a separate calibration set, so a more reliable judge counts for more.</p>
          <table>
            <thead><tr><Th k="judge">Judge</Th><Th k="dataset">Trained on</Th><Th num text="How much the judge's vote counts on HANS-style and MNLI-style tests. Higher = louder.">weight (HANS / MNLI)</Th><Th num k="accuracy">accuracy HANS / MNLI</Th></tr></thead>
            <tbody>{judges.map(m => (
              <tr key={m.name}><td className="mono small">{m.name.replace(/^judge-/, "")}<div className="muted small">{m.params}</div></td><td className="small">{m.training_data}</td>
                <td className="num">{m.judge.weight_binary?.toFixed(2)} / {m.judge.weight_3class?.toFixed(2)}</td>
                <td className="num">{pct(m.judge.hans_accuracy, 0)} / {pct(m.judge.mnli_accuracy, 0)}</td></tr>))}</tbody>
          </table>
          {legacy.length > 0 && <p className="figcap">Also kept for comparison: {legacy.map(m => m.name).join(", ")}, the original single judge (v1). It is right on only about half of HANS items, which is why it was replaced.</p>}
        </div>
        <div className="panel" id="synthetic">
          <h3>Synthetic models ({synth.length})</h3>
          <Plain>Not AI at all: tiny programs that answer using one shortcut on purpose. Because we know exactly why they fail, they act as an answer key for checking the platform's diagnosis.</Plain>
          <p className="muted small lead">Hand-written rules, each with one planted shortcut. Because the cause of each failure is known, they are the ground truth for testing whether the diagnosis names the right shortcut (RQ2).</p>
          <table>
            <tbody>{synth.map(m => (
              <tr key={m.name}><td className="mono small">{m.name.replace(/^synthetic-/, "")}</td><td className="small">{SHORTCUT_TEXT[m.shortcut] ?? m.shortcut}</td>
                <td><Link to={`/playground?model=${encodeURIComponent(m.name)}`} className="small">try →</Link></td></tr>))}</tbody>
          </table>
        </div>
      </section>
      <NextStep to="/studies" label="Findings" why="How these models compare across the full study: adaptive testing, attribution and predictive validity." />
    </div>
  );
}
