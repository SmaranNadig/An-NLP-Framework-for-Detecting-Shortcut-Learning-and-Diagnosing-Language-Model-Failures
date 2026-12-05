import { useEffect, useState } from "react";
import { api, pct } from "../api";
import { Fig, NextStep, PageHead, Term, heat } from "../components";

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
        <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))" }}>
          <div>
            <label htmlFor="rb-val">Validation</label>
            <select id="rb-val" value={validation} onChange={e => setValidation(e.target.value)}>
              {["full", "strict", "rules_only", "none"].map(v => <option key={v} value={v}>{v}</option>)}
            </select>
            <p className="help">{({ full: "All checks; judges flag but cannot veto. Recommended.", strict: "Judges can also reject edits.", rules_only: "Grammar and edit rules only.", none: "No checks; inflated by broken edits." } as Record<string, string>)[validation]}</p>
          </div>
          <div>
            <label htmlFor="rb-fd">Failure definition</label>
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
            <div style={{ overflowX: "auto" }}>
              <table className="heat">
                <thead><tr>
                  <th>Model</th><th className="num">orig. acc.</th><th className="num">after edits</th>
                  {ivs.map(iv => <th key={iv} className="num">{iv.replace(/_/g, " ")}</th>)}
                </tr></thead>
                <tbody>{models.map(([m, r]) => (
                  <tr key={m}>
                    <td className="small mono" style={{ minWidth: 200 }}>{m}</td>
                    <td className="num">{pct(r.original_accuracy)}</td>
                    <td className="num">{pct(r.transformed_accuracy)}</td>
                    {ivs.map(iv => {
                      const c = r.interventions[iv];
                      const tip = c ? `${c.k}/${c.n} failures · 95% CI ${pct(c.ci95[0])}–${pct(c.ci95[1])} · ${c.runs} run(s)` : "no tests";
                      return <td key={iv} className="cell" style={heat(c?.rate)} title={tip}>{c?.n ? pct(c.rate, 0) : "—"}</td>;
                    })}
                  </tr>))}</tbody>
              </table>
            </div>
            <Fig n="1">Darker cells mean more failures. Read a column to see which models share a weakness. "After edits" is accuracy on all edited pairs (<Term t="validated failure">validated</Term> tests only). Hover a cell for counts, the 95% Wilson interval and the number of runs pooled. "—" means the intervention produced no valid tests for that model.</Fig>
          </div>
          <div className="panel">
            <h3>Runs pooled ({block.runs.length})</h3>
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
