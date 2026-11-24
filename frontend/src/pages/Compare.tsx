import { useEffect, useState } from "react";
import { api, Experiment, pct } from "../api";
import { Curves, Fig, PageHead, heat } from "../components";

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
        aside="Pick runs to compare. Darker cells = more failures." />
      <div className="panel">
        <label>Completed experiments</label>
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
            <Fig n="1">Hover a cell for exact counts.</Fig>
          </div>
          <div className="panel"><h3>Query-budget discovery curves</h3><Curves series={rows.map(r => ({ name: r.key, points: r.mm.discovery_curve }))} /></div>
        </>
      )}
    </div>
  );
}
