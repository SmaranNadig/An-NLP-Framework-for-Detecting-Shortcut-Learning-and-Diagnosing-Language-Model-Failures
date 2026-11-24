import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { api, ci, Experiment, Metrics, pct } from "../api";
import { Curves, Diff, Fig, PageHead, RateBars, RateStat, Stat, StackBars } from "../components";

export default function ExperimentView() {
  const { id = "" } = useParams();
  const [e, setE] = useState<Experiment | null>(null);
  const [m, setM] = useState<Metrics | null>(null);
  const [tab, setTab] = useState("overview");

  useEffect(() => {
    let stop = false;
    const tick = async () => {
      const x = await api.experiment(id);
      if (stop) return;
      setE(x);
      if (["completed", "cancelled", "failed"].includes(x.status)) api.metrics(id).then(setM).catch(() => {});
      else setTimeout(tick, 2000);
    };
    tick();
    return () => { stop = true; };
  }, [id]);

  if (!e) return <p className="muted">Loading…</p>;
  const done = ["completed", "cancelled", "failed"].includes(e.status);
  const c = e.config;
  const polText: Record<string, string> = {
    ucb: "UCB bandit", linucb: "LinUCB bandit", random: "random edits", fixed: "fixed order", exhaustive: "all edits",
  };
  return (
    <div className="reveal">
      <PageHead eyebrow={`Experiment run · ${e.id}`} title={<>{e.name} <span className={`badge b-${e.status}`}>{e.status}</span></>}
        aside={<><b>{c.n_samples ?? "All"}</b> {c.dataset.toUpperCase()} pairs · <b>{c.models.join(", ")}</b> · {polText[c.policy] ?? c.policy} · {c.budget} queries per model</>}
        right={!done ? <button onClick={() => api.cancel(id)}>Cancel run</button> : undefined} />
      {e.error && <div className="panel err">{e.error}</div>}
      {!done && <Progress p={e.progress} />}
      {e.status !== "completed" && done && <div className="panel small"><b>Partial run.</b> Results below cover only the work finished before the run stopped.</div>}
      {m && (
        <div>
          <div className="tabs">
            {[["overview", "Robustness overview"], ["explorer", "Forensic explorer"], ["review", "Human review"], ["export", "Export & reproducibility"]].map(([k, l]) =>
              <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{l}</button>)}
          </div>
          <p className="tab-intro">{TAB_INTRO[tab]}</p>
          {tab === "overview" && <Overview m={m} />}
          {tab === "explorer" && <Explorer id={id} models={e.config.models} ivs={e.config.interventions} />}
          {tab === "review" && <Review id={id} />}
          {tab === "export" && <Export id={id} e={e} />}
        </div>
      )}
    </div>
  );
}

const TAB_INTRO: Record<string, string> = {
  overview: "Key numbers and charts for each model.",
  explorer: "Each test sentence. Click a row to see the edit and the model's answer.",
  review: "Mark edits as valid or not, to check the automatic checks.",
  export: "Download the data and see the exact versions used.",
};

function Progress({ p }: { p: any }) {
  const frac = p?.budget ? Math.min(1, (p.target_queries || 0) / p.budget) : p?.total ? p.done / p.total : 0;
  return (
    <div className="panel">
      <div className="row small"><b>{p?.phase || "queued"}</b>
        {p?.target_queries !== undefined && <span className="muted">{p.target_queries} target queries · {p.unique_failures} unique validated failures</span>}
        {p?.total !== undefined && <span className="muted">{p.done}/{p.total} samples validated</span>}</div>
      <div className="progress" style={{ marginTop: 8 }}><div style={{ width: `${frac * 100}%` }} /></div>
    </div>
  );
}

function Overview({ m }: { m: Metrics }) {
  const models = Object.keys(m.models);
  const ivs = Array.from(new Set(models.flatMap(k => Object.keys(m.models[k].by_intervention))));
  const bars = ivs.map(iv => {
    const row: any = { name: iv };
    models.forEach(k => {
      const r = m.models[k].by_intervention[iv]?.failure;
      row[k] = r?.rate ?? 0;
      row[`${k}_err`] = r?.ci95?.[0] !== null && r?.rate !== null ? [r.rate! - (r.ci95[0] ?? 0), (r.ci95[1] ?? 0) - r.rate!] : [0, 0];
    });
    return row;
  });
  const states = m.validation.states;
  const vdata = Object.entries(m.validation.by_intervention).map(([iv, s]) => ({ name: iv, accepted: s.accepted || 0, uncertain: s.uncertain || 0, rejected: s.rejected || 0, not_applicable: s.not_applicable || 0 }));
  return (
    <>
      {models.map(k => {
        const mm = m.models[k];
        const cats = Object.entries(m.diagnoses[k] || {}).sort((a, b) => b[1] - a[1]);
        return (
          <section key={k}>
            <div className="model-head"><h4>{k}</h4>{cats.slice(0, 3).map(([c, n]) => <span key={c} className="tag">{c.replace(/_/g, " ")} · {n}</span>)}</div>
            <div className="figures">
              <RateStat label="Original accuracy" r={mm.original_accuracy} hint="Score before edits." />
              <RateStat label="Accuracy after edits" r={mm.transformed_accuracy} hint="Score after edits." />
              <Stat label="Matched accuracy drop" value={pct(mm.matched_accuracy_drop.mean_diff)} sub={`${mm.matched_accuracy_drop.n} parents ${ci(mm.matched_accuracy_drop.ci95)}`} hot
                hint="How much the score fell." />
              <Stat label="Discovery efficiency" value={mm.failure_discovery_efficiency?.toFixed(3) ?? "—"} sub={`${mm.unique_validated_failures} failures / ${mm.target_queries} queries`}
                hint="Failures found per query." />
              <RateStat label="Invariance violation" r={mm.invariance_violation_rate} hint="Answer changed when it shouldn't." />
              <RateStat label="Directional failure" r={mm.directional_failure_rate} hint="Answer didn't change when it should." />
              <Stat label="Induced failures" value={String(mm.induced_unique_failures)}
                hint="Right before, wrong after." />
              <Stat label="Diagnoses" value={String(cats.reduce((a, [, n]) => a + n, 0))} sub="behavioural evidence only"
                hint="Failures linked to a shortcut." />
            </div>
          </section>
        );
      })}
      <div className="grid g2">
        <div className="panel"><h3>Failure rate by intervention</h3><RateBars data={bars} keys={models} />
          <Fig n="1">How often each edit breaks the model. Lines show 95% confidence.</Fig></div>
        <div className="panel"><h3>Discovery curve</h3><Curves series={models.map(k => ({ name: k, points: m.models[k].discovery_curve }))} />
          <Fig n="2">Failures found as more queries are used.</Fig></div>
      </div>
      <div className="grid g-wide">
        <div className="panel">
          <h3>Validation outcomes per family</h3>
          <StackBars data={vdata} keys={["accepted", "uncertain", "rejected", "not_applicable"]} colors={["var(--good)", "var(--warn)", "var(--bad)", "var(--rule-strong)"]} />
          <Fig n="3">{states.accepted || 0} edits passed the checks. Only these are tested. "Not applicable" = the sentence didn't fit the edit.</Fig>
        </div>
        <div className="panel">
          <h3>Why candidates were held back</h3>
          <table><tbody>
            {Object.entries(m.validation.rejection_reasons).sort((a, b) => b[1] - a[1]).map(([r, n]) => <tr key={r}><td>{r}</td><td className="num">{n}</td></tr>)}
            {m.validation.top_not_applicable_reasons.slice(0, 6).map(([r, n]) => <tr key={r}><td className="muted">{r}</td><td className="num">{n}</td></tr>)}
          </tbody></table>
        </div>
      </div>
      <p className="small muted mono">cost — {Object.entries(m.cost).map(([k, v]) => `${k.replace(/_/g, " ")} ${v}`).join(" · ")}</p>
    </>
  );
}

function Explorer({ id, models, ivs }: { id: string; models: string[]; ivs: string[] }) {
  const [q, setQ] = useState<any>({ model: "", intervention: "", only_failures: true, limit: 50, offset: 0 });
  const [data, setData] = useState<{ total: number; items: any[] }>({ total: 0, items: [] });
  const [open, setOpen] = useState<any>(null);
  useEffect(() => { api.examples(id, { ...q, state: q.only_failures ? undefined : "accepted" }).then(setData); }, [id, q]);
  return (
    <div className="grid explorer" style={{ gridTemplateColumns: open ? "minmax(0, 1.2fr) minmax(0, 1fr)" : "minmax(0, 1fr)" }}>
      <div className="panel">
        <div className="row" style={{ marginBottom: 10 }}>
          <select style={{ width: 200 }} value={q.model} onChange={e => setQ({ ...q, model: e.target.value, offset: 0 })}><option value="">all models</option>{models.map(m => <option key={m}>{m}</option>)}</select>
          <select style={{ width: 200 }} value={q.intervention} onChange={e => setQ({ ...q, intervention: e.target.value, offset: 0 })}><option value="">all interventions</option>{ivs.map(m => <option key={m}>{m}</option>)}</select>
          <label className="row" style={{ margin: 0 }}><input type="checkbox" style={{ width: "auto" }} checked={q.only_failures} onChange={e => setQ({ ...q, only_failures: e.target.checked, offset: 0 })} /> failures only</label>
          <span className="muted small">{data.total} cases</span>
        </div>
        <table>
          <thead><tr><th>Intervention</th><th>Transformed hypothesis</th><th>Expected</th><th>Predicted</th><th>Model</th></tr></thead>
          <tbody>{data.items.map(r => (
            <tr key={r.attempt_id} className="click" onClick={() => setOpen(r)}>
              <td>{r.intervention}<div className="muted small">{r.variant}</div></td>
              <td className="sent">{r.hypothesis}</td>
              <td>{r.expected_label}</td>
              <td><span className={`badge ${r.failure ? "b-fail" : "b-ok"}`}>{r.pred_label}</span></td>
              <td className="small">{r.model}</td>
            </tr>))}</tbody>
        </table>
        <div className="row" style={{ marginTop: 10 }}>
          <button disabled={q.offset === 0} onClick={() => setQ({ ...q, offset: Math.max(0, q.offset - q.limit) })}>Previous</button>
          <button disabled={q.offset + q.limit >= data.total} onClick={() => setQ({ ...q, offset: q.offset + q.limit })}>Next</button>
        </div>
      </div>
      {open && <Case r={open} onClose={() => setOpen(null)} />}
    </div>
  );
}

function Case({ r, onClose }: { r: any; onClose: () => void }) {
  return (
    <div className="panel sheet" style={{ alignSelf: "start", position: "sticky", top: 16 }}>
      <div className="row" style={{ justifyContent: "space-between" }}><h3>Forensic case</h3><button onClick={onClose}>Close</button></div>
      <div className="pair">
        <span className="k">Premise</span><span className="sent"><Diff a={r.orig_premise} b={r.premise} /></span>
        <span className="k">Hypothesis</span><span className="sent"><Diff a={r.orig_hypothesis} b={r.hypothesis} /></span>
        <span className="k">Intervention</span><span>{r.intervention} · {r.variant} · <i>{r.test_type}</i></span>
        <span className="k">Label rule</span><span>{r.label_rule}</span>
        <span className="k">Gold → expected</span><span>{r.gold_label} → <b>{r.expected_label}</b></span>
        <span className="k">Prediction</span><span>{r.orig_pred_label} → <b className={r.failure ? "err" : ""}>{r.pred_label}</b> {r.failure && <span className="badge b-fail">failure</span>}{r.induced_failure && <span className="badge">induced</span>}</span>
        <span className="k">Probabilities</span><span className="small">{Object.entries(r.orig_probs || {}).map(([k, v]: any) => `${k} ${pct(v)} → ${pct(r.pred_probs?.[k])}`).join(" · ")}</span>
        <span className="k">Validation</span><span><span className={`badge b-${r.validation?.state}`}>{r.validation?.state}</span> <span className="small muted">{Object.entries(r.validation?.checks || {}).filter(([, v]) => typeof v !== "boolean").map(([k, v]) => `${k}=${v}`).join(" · ")}</span></span>
      </div>
      {r.diagnosis && (
        <div style={{ marginTop: 12 }}>
          <h3>Diagnosis</h3>
          <div>{r.diagnosis.categories.map((c: string) => <span key={c} className="badge b-uncertain">{c.replace(/_/g, " ")}</span>)}</div>
          <ul className="evidence">{r.diagnosis.evidence.map((x: string, i: number) => <li key={i}>{x}</li>)}</ul>
          <p className="small muted">Status: {r.diagnosis.verification.replace(/_/g, " ")}. A behavioural failure does not establish the model's internal mechanism.</p>
        </div>
      )}
    </div>
  );
}

function Review({ id }: { id: string }) {
  const [items, setItems] = useState<any[]>([]);
  const [i, setI] = useState(0);
  const [who, setWho] = useState("");
  const [q, setQ] = useState<any>(null);
  const [label, setLabel] = useState("");
  const [msg, setMsg] = useState("");
  useEffect(() => {
    Promise.all(["accepted", "uncertain", "rejected"].map(s => api.examples(id, { state: s, limit: 40 }))).then(rs => {
      const seen = new Set<string>();
      const all = rs.flatMap(r => r.items).filter(x => x.candidate_id && !seen.has(x.candidate_id) && seen.add(x.candidate_id));
      setItems(all.sort(() => 0.5 - Math.random()));
    });
    api.annotations(id).then(setQ);
  }, [id]);
  const r = items[i];
  const save = async (valid: boolean) => {
    if (!who.trim()) { setMsg("Enter your name first."); return; }
    await api.annotate({ candidate_id: r.candidate_id, experiment_id: id, annotator: who, valid, label: valid ? (label || r.expected_label) : null });
    setMsg(""); setLabel(""); setI(i + 1); api.annotations(id).then(setQ);
  };
  return (
    <div className="grid g2">
      <div className="panel sheet">
        <h3>Annotate a candidate ({Math.min(i + 1, items.length)}/{items.length})</h3>
        <p className="small muted">Shown without the automatic decision to avoid anchoring. Is the transformed pair fluent, is the edit the intended one, and is the expected label correct?</p>
        <div style={{ marginBottom: 10 }}><label>Annotator</label><input value={who} onChange={e => setWho(e.target.value)} placeholder="your name" /></div>
        {r ? (
          <>
            <div className="pair">
              <span className="k">Premise</span><span className="sent"><Diff a={r.orig_premise ?? r.premise} b={r.premise} /></span>
              <span className="k">Hypothesis</span><span className="sent"><Diff a={r.orig_hypothesis ?? r.hypothesis} b={r.hypothesis} /></span>
              <span className="k">Intervention</span><span>{r.intervention}</span>
              <span className="k">Expected</span><span>{r.expected_label}</span>
            </div>
            <div style={{ marginTop: 10 }}><label>Correct label if different</label>
              <select value={label} onChange={e => setLabel(e.target.value)}><option value="">same as expected</option>{["entailment", "neutral", "contradiction", "non_entailment"].map(l => <option key={l}>{l}</option>)}</select></div>
            <div className="row" style={{ marginTop: 12 }}>
              <button className="primary" onClick={() => save(true)}>Valid test</button>
              <button onClick={() => save(false)}>Invalid test</button>
              <button onClick={() => setI(i + 1)}>Skip</button>
              {msg && <span className="err small">{msg}</span>}
            </div>
          </>
        ) : <p className="muted">No more candidates.</p>}
      </div>
      <div className="panel">
        <h3>Human-reviewed validation quality</h3>
        <table><thead><tr><th>Automatic state</th><th>Reviewed</th><th>Judged valid</th><th>95% CI</th></tr></thead>
          <tbody>{q && Object.entries(q.quality).map(([s, v]: any) =>
            <tr key={s}><td>{s}</td><td>{v.n}</td><td>{v.n ? pct(v.valid / v.n) : "—"}</td><td>{ci(v.ci95)}</td></tr>)}</tbody></table>
        <p className="small muted">The "accepted" row estimates the precision of automatic validation.</p>
      </div>
    </div>
  );
}

function Export({ id, e }: { id: string; e: Experiment }) {
  const [rep, setRep] = useState<any>(null);
  useEffect(() => { api.report(id).then(setRep); }, [id]);
  return (
    <div className="grid g2">
      <div className="panel">
        <h3>Downloads</h3>
        <ul>{rep && Object.entries(rep.exports).map(([k, u]: any) => <li key={k}><a href={u}>{k.replace(/_/g, " ")}</a></li>)}</ul>
      </div>
      <div className="panel">
        <h3>Reproducibility manifest</h3>
        <pre>{JSON.stringify({ code_version: e.manifest?.code_version, software: e.manifest?.software, dataset: e.manifest?.dataset_manifest, models: e.manifest?.models, validator: e.manifest?.validator }, null, 2)}</pre>
      </div>
    </div>
  );
}
