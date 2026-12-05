import { useEffect, useState } from "react";
import { api, Experiment, pct } from "../api";
import { Curves, Fig, Guide, NextStep, PageHead, heat } from "../components";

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
        <label>Completed experiments</label>
        {!exps.length && <p className="muted small">No finished runs yet. Start one on the <a href="/">Experiments</a> page.</p>}
        <div className="checks">{exps.map(e => <label key={e.id}><input type="checkbox" checked={sel.includes(e.id)} onChange={() => setSel(sel.includes(e.id) ? sel.filter(x => x !== e.id) : [...sel, e.id])} />{e.name} <span className="muted small">{e.config.dataset} · {e.config.policy}</span></label>)}</div>
      </div>
      {rows.length > 0 && (
        <>
          <div className="panel">
            <h3>Failure-rate heatmap (model × intervention)</h3>
            <table className="heat">
              <thead><tr><th>Model / run</th><th className="num">orig. acc.</th>{ivs.map(iv => <th key={iv} className="num">{iv.replace(/_/g, " ")}</th>)}<th className="num">efficiency</th></tr></thead>
              <tbody>{rows.map(r => (
                <tr key={r.key}><td className="small mono" style={{ minWidth: 220 }}>{r.key}</td><td className="num">{pct(r.mm.original_accuracy.rate)}</td>
                  {ivs.map(iv => { const f = r.mm.by_intervention[iv]?.failure; return <td key={iv} className="cell" style={heat(f?.rate)} title={`${f?.k}/${f?.n}`}>{pct(f?.rate, 0)}</td>; })}
                  <td className="num">{r.mm.failure_discovery_efficiency?.toFixed(3)}</td></tr>))}</tbody>
            </table>
            <Fig n="1">Hover a cell for exact counts (failures / tests). Read across a row to find a model's weak spots; read down a column to see which models share a weakness. A row with high original accuracy but dark cells is relying on shortcuts. Efficiency is failures found per query and depends on the run's policy.</Fig>
            <Guide title="Comparing runs fairly">
              <p className="small">Rates are only directly comparable between runs on the same dataset with the same validation setting. Different policies test different mixes of edits, so compare failure rates per column, not total failure counts. For a matrix pooled over every run, see the Robustness matrix.</p>
            </Guide>
          </div>
          <div className="panel"><h3>Query-budget discovery curves</h3><Curves series={rows.map(r => ({ name: r.key, points: r.mm.discovery_curve }))} />
            <Fig n="2">Failures found as each run spent its budget. Steeper is better for the testing policy. Curves from different datasets are not comparable.</Fig></div>
        </>
      )}
      <NextStep to="/robustness" label="Robustness matrix" why="Pool every finished run into one model × edit matrix with tighter confidence intervals." />
    </div>
  );
}
