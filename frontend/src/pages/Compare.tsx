import { useEffect, useState } from "react";
import { api, Experiment, pct } from "../api";
import { Curves, EDIT_PLAIN, Fig, Guide, HeatCell, HeatLegend, Info, NextStep, PageHead, Plain, Th } from "../components";

export default function Compare() {
  const [exps, setExps] = useState<Experiment[]>([]);
  const [sel, setSel] = useState<string[]>([]);
  const [data, setData] = useState<Record<string, any>>({});
  useEffect(() => { api.experiments().then(x => { const d = x.filter(e => e.status === "completed"); setExps(d); setSel(d.slice(0, 2).map(e => e.id)); }); }, []);
  useEffect(() => { if (sel.length) api.compare(sel).then(setData); else setData({}); }, [sel]);

  const rows: { key: string; mm: any }[] = Object.entries(data).flatMap(([id, d]: any) =>
    Object.entries(d.models).map(([m, mm]) => ({ key: `${m} · ${d.name} (${d.config.policy})`, mm })));
  const ivs = Array.from(new Set(rows.flatMap(r => Object.keys(r.mm.by_intervention))));

  return (
    <div className="reveal">
      <PageHead eyebrow="Model comparison" title="Where each model breaks"
        aside="Tick finished runs to put their models side by side. Each row is one model in one run; each column is one edit type. Darker cells mean the model fails that edit more often." />
      <div className="panel">
        <Plain>Pick two or more finished experiments. Their models then appear as rows in one table, so you can see at a glance which model is fooled by which kind of edit.</Plain>
        <label>Completed experiments</label>
        {!exps.length && <p className="muted small">No finished runs yet. Start one on the <a href="/experiments">Experiments</a> page.</p>}
        <div className="checks">{exps.map(e => <label key={e.id}><input type="checkbox" checked={sel.includes(e.id)} onChange={() => setSel(sel.includes(e.id) ? sel.filter(x => x !== e.id) : [...sel, e.id])} />{e.name} <span className="muted small">{e.config.dataset} · {e.config.policy}</span></label>)}</div>
      </div>
      {rows.length > 0 && (
        <>
          <div className="panel">
            <h3>Failure-rate heatmap (model × intervention)</h3>
            <Plain>Each row is a model, each column one kind of edit. The number is how often that edit fooled that model; darker red means more often. Hover a cell to have it read out, or a column name to learn what that edit does. A model that scores well on the original pairs but has dark cells is probably relying on shortcuts.</Plain>
            <div style={{ marginBottom: 8 }}><HeatLegend /></div>
            <Weakest rows={rows} ivs={ivs} />
            <div style={{ overflowX: "auto" }}>            <table className="heat">
              <thead><tr><Th text="The model, and the experiment run it comes from.">Model / run</Th><Th num text="Accuracy on the original, unedited pairs: the usual benchmark score.">orig. acc.</Th>{ivs.map(iv => <Th key={iv} num text={EDIT_PLAIN[iv]}>{iv.replace(/_/g, " ")}</Th>)}<Th num k="discovery efficiency">efficiency</Th></tr></thead>
              <tbody>{rows.map(r => (
                <tr key={r.key}><td className="small mono" style={{ minWidth: 220 }}>{r.key}</td><td className="num">{pct(r.mm.original_accuracy.rate)}</td>
                  {ivs.map(iv => { const f = r.mm.by_intervention[iv]?.failure; return <HeatCell key={iv} v={f?.rate} k={f?.k} n={f?.n} who={r.key.split(" · ")[0]} what={iv.replace(/_/g, " ")} />; })}
                  <td className="num">{r.mm.failure_discovery_efficiency?.toFixed(3)}</td></tr>))}</tbody>
            </table>
            </div>
            <Fig n="1">Hover a cell for exact counts (failures / tests). Read across a row to find a model's weak spots; read down a column to see which models share a weakness. A row with high original accuracy but dark cells is relying on shortcuts. Efficiency is failures found per query and depends on the run's policy.</Fig>
            <Guide title="Comparing runs fairly">
              <p className="small">Rates are only directly comparable between runs on the same dataset with the same validation setting. Different policies test different mixes of edits, so compare failure rates per column, not total failure counts. For a matrix pooled over every run, see the Robustness matrix.</p>
            </Guide>
          </div>
          <div className="panel"><h3>Query-budget discovery curves <Info k="discovery efficiency" /></h3>
            <Plain>How quickly each run found mistakes as it asked more questions. This judges the testing strategy, not the model: a steeper line found problems with fewer questions.</Plain><Curves series={rows.map(r => ({ name: r.key, points: r.mm.discovery_curve }))} />
            <Fig n="2">Failures found as each run spent its budget. Steeper is better for the testing policy. Curves from different datasets are not comparable.</Fig></div>
        </>
      )}
      <NextStep to="/robustness" label="Robustness matrix" why="Pool every finished run into one model × edit matrix with tighter confidence intervals." />
    </div>
  );
}

/** One plain line per model: its single weakest edit type. */
function Weakest({ rows, ivs }: { rows: { key: string; mm: any }[]; ivs: string[] }) {
  const lines = rows.map(r => {
    const w = ivs.map(iv => [iv, r.mm.by_intervention[iv]?.failure] as [string, any]).filter(([, f]) => f?.n).sort((a, b) => b[1].rate - a[1].rate)[0];
    return w ? <li key={r.key}><b>{r.key.split(" · ")[0]}</b>: weakest on <b>{w[0].replace(/_/g, " ")}</b>, fooled {pct(w[1].rate, 0)} of the time.</li> : null;
  }).filter(Boolean);
  return lines.length ? <Plain title="Weakest spots"><ul>{lines}</ul></Plain> : null;
}
