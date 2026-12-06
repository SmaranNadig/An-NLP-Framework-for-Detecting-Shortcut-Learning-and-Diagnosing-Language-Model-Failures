import { useEffect, useState } from "react";
import { api, pct } from "../api";
import { EDIT_PLAIN, Fig, HeatCell, HeatLegend, Info, NextStep, PageHead, Plain, Term, Th } from "../components";

const DS_LABEL: Record<string, string> = { hans: "HANS", mnli: "MNLI", anli_r1: "ANLI R1" };

export default function Robustness() {
  const [validation, setValidation] = useState("full");
  const [failureDef, setFailureDef] = useState("checklist");
  const [data, setData] = useState<any>(null);
  const [ds, setDs] = useState<string>("");
  const [err, setErr] = useState("");

  useEffect(() => {
    setErr("");
    api.robustness(validation, failureDef)
      .then(d => { setData(d); const keys = Object.keys(d.datasets); setDs(k => (keys.includes(k) ? k : keys[0] ?? "")); })
      .catch(e => setErr(String(e.message ?? e)));
  }, [validation, failureDef]);

  const block = data?.datasets?.[ds];
  const models: [string, any][] = block ? Object.entries(block.models) : [];
  const ivs = Array.from(new Set(models.flatMap(([, r]) => Object.keys(r.interventions)))).sort();

  return (
    <div className="reveal">
      <PageHead eyebrow="Robustness matrix" title="Every model, every run, pooled"
        aside="Failure rates added up over every finished run on a dataset, so each cell rests on more tests than any single run. Only runs with the same validation setting and failure definition are pooled, because mixing them would compare different things." />
      <div className="panel">
        <Plain>One experiment may test only a few hundred pairs, so its numbers are rough. This page adds together every finished experiment on the same dataset, giving steadier numbers. The two settings below only decide which experiments can fairly be added together; the defaults are the right choice for most people.</Plain>
        <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))" }}>
          <div>
            <label htmlFor="rb-val">Validation <Info k="validation" /></label>
            <select id="rb-val" value={validation} onChange={e => setValidation(e.target.value)}>
              {["full", "strict", "rules_only", "none"].map(v => <option key={v} value={v}>{v}</option>)}
            </select>
            <p className="help">{({ full: "All checks; judges flag but cannot veto. Recommended.", strict: "Judges can also reject edits.", rules_only: "Grammar and edit rules only.", none: "No checks; inflated by broken edits." } as Record<string, string>)[validation]}</p>
          </div>
          <div>
            <label htmlFor="rb-fd">Failure definition <Info k="failure" /></label>
            <select id="rb-fd" value={failureDef} onChange={e => setFailureDef(e.target.value)}>
              {["checklist", "incorrect", "induced"].map(v => <option key={v} value={v}>{v}</option>)}
            </select>
            <p className="help">{({ checklist: "Fails the test's own rule: on an invariance test the answer changed; on a directional or MFT test it differs from the expected label.", incorrect: "Wrong against the expected label, regardless of the original answer.", induced: "Right before the edit, wrong after: the edit caused it." } as Record<string, string>)[failureDef]}</p>
          </div>
        </div>
      </div>
      {err && <div className="panel"><p className="muted">Could not load: {err}</p></div>}
      {data && Object.keys(data.datasets).length === 0 && (
        <div className="panel"><p className="muted">No finished runs with these settings yet.</p></div>
      )}
      {data && Object.keys(data.datasets).length > 0 && (
        <div className="tabs" role="tablist">
          {Object.keys(data.datasets).map(k => (
            <button key={k} role="tab" aria-selected={k === ds} className={k === ds ? "on" : ""} onClick={() => setDs(k)}>
              {DS_LABEL[k] ?? k}
            </button>
          ))}
        </div>
      )}
      {block && (
        <>
          <div className="panel">
            <h3>Failure rate by model and intervention · {DS_LABEL[ds] ?? ds}</h3>
            <Plain>Rows are models, columns are kinds of edit. Each number is how often that edit fooled that model, pooled over every run; darker red = fooled more often. Compare "orig. acc." with "after edits": a big fall means the model's normal score overstates what it understands.</Plain>
            <div style={{ marginBottom: 8 }}><HeatLegend /></div>
            <Summary models={models} ivs={ivs} />
            <div style={{ overflowX: "auto" }}>
              <table className="heat">
                <thead><tr>
                  <Th k="target model">Model</Th><Th num text="Accuracy on the original, unedited pairs: the usual benchmark score.">orig. acc.</Th><Th num text="Accuracy on all the edited pairs. Lower than the original score means small edits trip the model up.">after edits</Th>
                  {ivs.map(iv => <Th key={iv} num text={EDIT_PLAIN[iv]}>{iv.replace(/_/g, " ")}</Th>)}
                </tr></thead>
                <tbody>{models.map(([m, r]) => (
                  <tr key={m}>
                    <td className="small mono" style={{ minWidth: 200 }}>{m}</td>
                    <td className="num">{pct(r.original_accuracy)}</td>
                    <td className="num">{pct(r.transformed_accuracy)}</td>
                    {ivs.map(iv => {
                      const c = r.interventions[iv];
                      return <HeatCell key={iv} v={c?.rate} k={c?.k} n={c?.n} who={m} what={iv.replace(/_/g, " ")}
                        extra={c ? `The true rate is very likely between ${pct(c.ci95[0], 0)} and ${pct(c.ci95[1], 0)}; pooled from ${c.runs} run(s).` : undefined} />;
                    })}
                  </tr>))}</tbody>
              </table>
            </div>
            <Fig n="1">Darker cells mean more failures. Read a column to see which models share a weakness. "After edits" is accuracy on all edited pairs (<Term t="validated failure">validated</Term> tests only). Hover a cell for counts, the 95% Wilson interval and the number of runs pooled. "—" means the intervention produced no valid tests for that model.</Fig>
          </div>
          <div className="panel">
            <h3>Runs pooled ({block.runs.length})</h3>
            <Plain>The experiments whose results were added together above. Click one to see it on its own.</Plain>
            <ul className="small">
              {block.runs.map((r: any) => <li key={r.id}><a href={`/experiments/${r.id}`}>{r.name}</a> <span className="muted mono">{r.policy} · {r.id}</span></li>)}
            </ul>
          </div>
        </>
      )}
      <NextStep to="/studies" label="Research findings" why="The controlled study behind these numbers: does adaptive testing help, can we name the shortcut, and do the scores predict errors elsewhere?" />
    </div>
  );
}

/** Plain summary: the biggest accuracy fall and each model's weakest edit. */
function Summary({ models, ivs }: { models: [string, any][]; ivs: string[] }) {
  const fall = models.map(([m, r]) => [m, (r.original_accuracy ?? 0) - (r.transformed_accuracy ?? 0)] as [string, number]).sort((a, b) => b[1] - a[1])[0];
  const lines = models.map(([m, r]) => {
    const w = ivs.map(iv => [iv, r.interventions[iv]] as [string, any]).filter(([, c]) => c?.n >= 10).sort((a, b) => b[1].rate - a[1].rate)[0];
    return w ? <li key={m}><b>{m}</b>: weakest on <b>{w[0].replace(/_/g, " ")}</b> ({pct(w[1].rate, 0)} fooled, {w[1].n} tests)</li> : null;
  }).filter(Boolean);
  if (!lines.length) return null;
  return (
    <Plain title="At a glance">
      {fall && fall[1] > 0.02 && <p>The biggest gap between normal and edited accuracy is <b>{fall[0]}</b>: it loses {Math.round(fall[1] * 100)} points when the sentences are edited.</p>}
      <ul>{lines}</ul>
      <p className="muted">Only edits with at least 10 tests are counted here, so one unlucky case cannot dominate.</p>
    </Plain>
  );
}
