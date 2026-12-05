import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { Fragment } from "react";
import { Link } from "react-router-dom";
import { ci, pct, Rate } from "./api";

export const COLORS = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)", "var(--c6)"];
const AX = { fontSize: 10.5, fill: "var(--muted)", fontFamily: "IBM Plex Sans, sans-serif" };
const TIP = { background: "var(--panel)", border: "1px solid var(--rule-strong)", borderRadius: 6, color: "var(--ink)", fontFamily: "IBM Plex Sans, sans-serif", fontSize: 12 };
const nice = (v: string) => String(v).replace(/_/g, " ");

/** Dark banner at the top of each page: title, one-paragraph context, optional extra content. */
export function PageHead({ eyebrow, title, aside, right, children }: { eyebrow: string; title: React.ReactNode; aside?: React.ReactNode; right?: React.ReactNode; children?: React.ReactNode }) {
  return (
    <header className="hero">
      <div className="hero-top">
        <div>
          <div className="eyebrow">{eyebrow}</div>
          <h2>{title}</h2>
          {aside && <p className="aside">{aside}</p>}
        </div>
        {right && <div className="hero-right">{right}</div>}
      </div>
      {children}
    </header>
  );
}

/** The six stages every experiment goes through, shown as a strip. */
export const PIPELINE: [string, string][] = [
  ["Parse", "find subject, verb, object"],
  ["Edit", "change one thing in the sentence"],
  ["Check", "keep only valid edits"],
  ["Choose", "pick the most useful edit"],
  ["Re-test", "ask the model again"],
  ["Diagnose", "name the likely shortcut"],
];
export function Pipeline({ active }: { active?: string }) {
  return (
    <ol className="pipeline">
      {PIPELINE.map(([k, d]) => <li key={k} className={active === k ? "on" : ""}><b>{k}</b><span>{d}</span></li>)}
    </ol>
  );
}

/** Collapsible "how to read this" box. */
export function Guide({ title = "How to read this page", children, open = false }: { title?: string; children: React.ReactNode; open?: boolean }) {
  return <details className="guide" open={open}><summary>{title}</summary><div className="guide-body">{children}</div></details>;
}

/** One-line question and one-line takeaway above a result. */
export function Context({ q, take }: { q: string; take: React.ReactNode }) {
  return (
    <div className="context">
      <div><span className="k">Question</span><p>{q}</p></div>
      <div className="take"><span className="k">Answer</span><p>{take}</p></div>
    </div>
  );
}

/** Plain-language definitions used across pages. Hover a <Term> to see one. */
export const GLOSSARY: Record<string, string> = {
  "NLI": "Natural language inference: given a premise, decide if a hypothesis is entailed, contradicted, or neither (neutral).",
  "entailment": "The premise guarantees the hypothesis is true.",
  "non-entailment": "The premise does not guarantee the hypothesis (HANS merges neutral and contradiction into this).",
  "premise / hypothesis": "The two sentences being compared. The model decides whether the premise supports the hypothesis.",
  "shortcut": "A surface cue the model uses instead of meaning, e.g. 'every word of the hypothesis appears in the premise, so it must be true'.",
  "HANS": "A test set built so that word-overlap shortcuts give the wrong answer (McCoy et al., 2019).",
  "MNLI": "Multi-Genre NLI: the crowd-written dataset most of these models were trained on.",
  "ANLI": "Adversarial NLI: pairs written by people specifically to fool strong models.",
  "intervention": "A small, controlled edit to a sentence pair, with a rule for what the correct answer becomes.",
  "invariance test": "The edit should not change the answer (e.g. renaming a person).",
  "directional test": "The edit should change the answer in a known direction (e.g. adding 'not').",
  "MFT": "Minimum-functionality test: a newly built pair with a known answer that checks one basic skill.",
  "validated failure": "A wrong answer on an edit that passed every validity check. Failures on broken edits are not counted.",
  "judge ensemble": "Three independent NLI models whose reliability-weighted vote double-checks that an edit's expected label is right.",
  "query": "One call to the model being tested. Budgets are counted in queries.",
  "discovery efficiency": "Unique validated failures found per target-model query. Higher means testing is cheaper.",
  "bandit": "An algorithm that learns which edit types tend to expose failures and tries them more often.",
  "oracle": "A cheating policy that already knows which edits fail. It is the best any policy could do.",
  "95% CI": "Range that would contain the true value in 95% of repeated experiments. Wide ranges mean few data points.",
  "macro-F1": "Accuracy-like score averaged equally over categories, so rare categories count as much as common ones. 1 is perfect.",
  "Spearman ρ": "Rank correlation from −1 to 1. Near 1: models that fail our test more also fail the held-out set more.",
  "partial ρ": "Correlation left after removing what plain MNLI accuracy already explains. Tests whether a diagnostic adds new information.",
  "Holm correction": "Adjusts p-values because many tests were run at once, so chance hits are not reported as findings.",
  "contrast consistency": "Share of sentence pairs where the model is right on the original and on every edited version.",
  "ECE": "Expected calibration error: gap between how confident the model is and how often it is right. 0 is perfect.",
  "Cohen's h": "Effect size for a change in accuracy. 0.2 small, 0.5 medium, 0.8 large.",
  "occlusion": "Remove one word at a time and measure how much the model's confidence moves; big moves mark the words it relies on.",
  "Integrated Gradients": "A white-box method that credits each input word with part of the model's decision.",
};

/** Inline jargon with a hover definition. */
export function Term({ t, children }: { t: keyof typeof GLOSSARY | string; children?: React.ReactNode }) {
  return <abbr className="term" title={GLOSSARY[t] ?? ""}>{children ?? t}</abbr>;
}

/** The full glossary, collapsible. */
export function Glossary({ only, title = "Glossary" }: { only?: string[]; title?: string }) {
  const keys = only ?? Object.keys(GLOSSARY);
  return (
    <Guide title={title}>
      <dl className="terms">{keys.map(k => <Fragment key={k}><dt>{k}</dt><dd>{GLOSSARY[k]}</dd></Fragment>)}</dl>
    </Guide>
  );
}

/** Footer card pointing to the next page in the reading order. */
export function NextStep({ to, label, why }: { to: string; label: string; why: string }) {
  return (
    <Link className="next" to={to}>
      <span className="k">Next</span>
      <span className="t">{label} →</span>
      <span className="w">{why}</span>
    </Link>
  );
}

export function Stat({ label, value, sub, hot, hint }: { label: string; value: string; sub?: string; hot?: boolean; hint?: string }) {
  return (
    <div className="stat" title={hint}>
      <div className="l">{label}</div><div className={`v${hot ? " hot" : ""}`}>{value}</div>
      {sub && <div className="s">{sub}</div>}{hint && <div className="hint">{hint}</div>}
    </div>
  );
}

export function RateStat({ label, r, hot, hint }: { label: string; r: Rate; hot?: boolean; hint?: string }) {
  return <Stat label={label} value={pct(r.rate)} sub={`${r.k}/${r.n} ${ci(r.ci95)}`} hot={hot} hint={hint} />;
}

export function Fig({ n, children }: { n: string; children: React.ReactNode }) {
  return <p className="figcap">{children}</p>;
}

/** Word-level diff between original and transformed sentence (LCS). */
export function Diff({ a, b }: { a: string; b: string }) {
  const x = (a || "").split(/\s+/), y = (b || "").split(/\s+/);
  const n = x.length, m = y.length;
  const L = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    L[i][j] = x[i] === y[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out: JSX.Element[] = [];
  let i = 0, j = 0, k = 0;
  while (i < n || j < m) {
    if (i < n && j < m && x[i] === y[j]) { out.push(<span key={k++}>{x[i]} </span>); i++; j++; }
    else if (j < m && (i >= n || L[i][j + 1] >= L[i + 1][j])) { out.push(<ins key={k++}>{y[j]}</ins>, <span key={k++}> </span>); j++; }
    else { out.push(<del key={k++}>{x[i]}</del>, <span key={k++}> </span>); i++; }
  }
  return <span>{out}</span>;
}

/* ---------- dependency-arc figure (signature element) ---------- */
type Arc = { h: number; d: number; rel: string; hot?: boolean };
function ArcSentence({ words, arcs, y, delay = 0 }: { words: string[]; arcs: Arc[]; y: number; delay?: number }) {
  const W = 236, step = W / words.length, X = (i: number) => step * i + step / 2;
  return (
    <g>
      {arcs.map((a, i) => {
        const x1 = X(a.h), x2 = X(a.d), hgt = 10 + Math.abs(a.h - a.d) * 9;
        const tip = x2 + (x2 > x1 ? -2 : 2);
        return (
          <g key={i}>
            <path className={`draw ${a.hot ? "hot" : ""}`} style={{ animationDelay: `${delay + i * 0.12}s` }}
              d={`M ${x1} ${y - 14} C ${x1} ${y - 14 - hgt}, ${x2} ${y - 14 - hgt}, ${tip} ${y - 15}`} />
            <text className={`lbl ${a.hot ? "hotl" : ""}`} x={(x1 + x2) / 2} y={y - 14 - hgt * 0.75 + 3} textAnchor="middle">{a.rel}</text>
          </g>
        );
      })}
      {words.map((w, i) => <text key={i} x={X(i)} y={y} textAnchor="middle" fontSize="14">{w}</text>)}
    </g>
  );
}

export function DepArcFigure() {
  const words1 = ["The", "doctor", "paid", "the", "lawyer"];
  const words2 = ["The", "lawyer", "paid", "the", "doctor"];
  const arcs: Arc[] = [{ h: 2, d: 1, rel: "nsubj", hot: true }, { h: 2, d: 4, rel: "dobj", hot: true }, { h: 1, d: 0, rel: "det" }, { h: 4, d: 3, rel: "det" }];
  return (
    <svg className="arcs" viewBox="0 0 236 172" width="100%" role="img"
      aria-label="Dependency parse of 'The doctor paid the lawyer' and its role-reversed version 'The lawyer paid the doctor'">
      <ArcSentence words={words1} arcs={arcs} y={60} />
      <text className="lbl" x="118" y="84" textAnchor="middle">↓ swap nsubj ↔ dobj</text>
      <ArcSentence words={words2} arcs={arcs} y={146} delay={0.6} />
      <text className="lbl hotl" x="118" y="168" textAnchor="middle">gold label → non-entailment</text>
    </svg>
  );
}

/* ---------- charts ---------- */
export function RateBars({ data, keys, height = 280 }: { data: any[]; keys: string[]; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: -8, bottom: 4 }} barCategoryGap="22%">
        <CartesianGrid stroke="var(--rule)" vertical={false} />
        <XAxis dataKey="name" interval={0} tick={{ ...AX, angle: -28, textAnchor: "end" } as any} height={62} tickLine={false} axisLine={{ stroke: "var(--rule-strong)" }} tickFormatter={nice} />
        <YAxis tickFormatter={v => `${Math.round(v * 100)}%`} domain={[0, 1]} tick={AX} tickLine={false} axisLine={false} />
        <Tooltip formatter={(v: number) => pct(v)} contentStyle={TIP} cursor={{ fill: "var(--panel-2)" }} />
        <Legend wrapperStyle={{ fontSize: 11 }} iconType="square" />
        {keys.map((k, i) => (
          <Bar key={k} dataKey={k} fill={COLORS[i % COLORS.length]}>
            <ErrorBar dataKey={`${k}_err`} width={3} stroke="var(--ink-2)" />
          </Bar>
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Generic grouped bars for plain numbers (no CI). */
export function GroupBars({ data, keys, height = 260, percent = false, domain }: { data: any[]; keys: string[]; height?: number; percent?: boolean; domain?: [number, number] }) {
  const fmt = (v: number) => percent ? `${Math.round(v * 100)}%` : v.toFixed(2);
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: -8, bottom: 4 }} barCategoryGap="20%">
        <CartesianGrid stroke="var(--rule)" vertical={false} />
        <XAxis dataKey="name" interval={0} tick={{ ...AX, angle: -28, textAnchor: "end" } as any} height={58} tickLine={false} axisLine={{ stroke: "var(--rule-strong)" }} tickFormatter={(v: string) => nice(v).replace(/-mnli$/, "").replace(/^synthetic-/, "syn·")} />
        <YAxis tickFormatter={fmt} domain={domain ?? [0, "auto"]} tick={AX} tickLine={false} axisLine={false} />
        <Tooltip formatter={(v: number) => percent ? pct(v) : v.toFixed(3)} contentStyle={TIP} cursor={{ fill: "var(--panel-2)" }} />
        <Legend wrapperStyle={{ fontSize: 11 }} iconType="square" />
        {keys.map((k, i) => <Bar key={k} dataKey={k} fill={COLORS[i % COLORS.length]} />)}
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Horizontal bars with one highlighted row (e.g. attribution macro-F1). */
export function HBars({ data, height, highlight }: { data: { name: string; value: number }[]; height?: number; highlight?: string }) {
  return (
    <ResponsiveContainer width="100%" height={height ?? data.length * 34 + 30}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 40, left: 8, bottom: 4 }}>
        <CartesianGrid stroke="var(--rule)" horizontal={false} />
        <XAxis type="number" domain={[0, 1]} tick={AX} tickLine={false} axisLine={{ stroke: "var(--rule-strong)" }} />
        <YAxis type="category" dataKey="name" width={210} tick={{ ...AX, fill: "var(--ink-2)" }} tickLine={false} axisLine={false} />
        <Tooltip formatter={(v: number) => v.toFixed(3)} contentStyle={TIP} cursor={{ fill: "var(--panel-2)" }} />
        <Bar dataKey="value" barSize={14} label={{ position: "right", fontSize: 11, fontFamily: "IBM Plex Mono", fill: "var(--ink-2)", formatter: (v: number) => v.toFixed(2) }}>
          {data.map(d => <Cell key={d.name} fill={d.name === highlight ? "var(--c1)" : "var(--c6)"} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Stacked horizontal bars: validation outcome per intervention family. */
export function StackBars({ data, keys, colors, height }: { data: any[]; keys: string[]; colors: string[]; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height ?? data.length * 34 + 50}>
      <BarChart data={data} layout="vertical" stackOffset="expand" margin={{ top: 4, right: 8, left: 8, bottom: 4 }}>
        <XAxis type="number" tickFormatter={v => `${Math.round(v * 100)}%`} tick={AX} tickLine={false} axisLine={{ stroke: "var(--rule-strong)" }} />
        <YAxis type="category" dataKey="name" width={128} tick={{ ...AX, fill: "var(--ink-2)" }} tickFormatter={nice} tickLine={false} axisLine={false} />
        <Tooltip contentStyle={TIP} cursor={{ fill: "var(--panel-2)" }} />
        <Legend wrapperStyle={{ fontSize: 11 }} iconType="square" />
        {keys.map((k, i) => <Bar key={k} dataKey={k} stackId="s" fill={colors[i]} barSize={14} name={nice(k)} />)}
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Scatter of diagnostic score vs held-out error, one point per model. */
export function ScatterPlot({ points, xLabel, yLabel, height = 220 }: { points: { x: number; y: number; name: string }[]; xLabel: string; yLabel: string; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ScatterChart margin={{ top: 8, right: 12, left: -6, bottom: 18 }}>
        <CartesianGrid stroke="var(--rule)" />
        <XAxis type="number" dataKey="x" name={xLabel} tickFormatter={v => `${Math.round(v * 100)}%`} tick={AX} tickLine={false} axisLine={{ stroke: "var(--rule-strong)" }}
          label={{ value: xLabel, position: "insideBottom", offset: -10, style: { ...AX } }} />
        <YAxis type="number" dataKey="y" name={yLabel} tickFormatter={v => `${Math.round(v * 100)}%`} tick={AX} tickLine={false} axisLine={false} domain={["auto", "auto"]} />
        <ZAxis range={[46, 46]} />
        <Tooltip contentStyle={TIP} formatter={(v: number) => pct(v)} labelFormatter={() => ""}
          content={({ payload }: any) => payload?.length ? <div style={{ ...TIP, padding: 8 }}>{payload[0].payload.name}<br />{xLabel} {pct(payload[0].payload.x)}<br />{yLabel} {pct(payload[0].payload.y)}</div> : null} />
        <Scatter data={points}>
          {points.map(p => <Cell key={p.name} fill={p.name.startsWith("synthetic") ? "var(--c6)" : "var(--c1)"} stroke="var(--panel)" strokeWidth={1} />)}
        </Scatter>
      </ScatterChart>
    </ResponsiveContainer>
  );
}

export function Curves({ series, xLabel = "target-model queries", yLabel = "unique validated failures", height = 290 }: { series: { name: string; points: [number, number][] }[]; xLabel?: string; yLabel?: string; height?: number }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart margin={{ top: 8, right: 16, left: 0, bottom: 18 }}>
        <CartesianGrid stroke="var(--rule)" vertical={false} />
        <XAxis type="number" dataKey="x" tick={AX} tickLine={false} axisLine={{ stroke: "var(--rule-strong)" }} label={{ value: xLabel, position: "insideBottom", offset: -10, style: AX }} />
        <YAxis tick={AX} tickLine={false} axisLine={false} label={{ value: yLabel, angle: -90, position: "insideLeft", offset: 14, style: { ...AX, textAnchor: "middle" } }} />
        <Tooltip contentStyle={TIP} formatter={(v: number) => v.toFixed(1)} />
        <Legend wrapperStyle={{ fontSize: 11 }} verticalAlign="top" iconType="plainline" />
        <ReferenceLine y={0} stroke="var(--rule-strong)" />
        {series.map((s, i) => (
          <Line key={s.name} name={s.name} data={s.points.map(([x, y]) => ({ x, y }))} dataKey="y" stroke={COLORS[i % COLORS.length]} dot={false} strokeWidth={i === 0 ? 1.6 : 2.2}
            strokeDasharray={s.name === "random" || s.name === "fixed" ? "4 3" : undefined} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export function heat(v: number | null | undefined) {
  if (v === null || v === undefined) return {};
  return { background: `color-mix(in srgb, var(--bad) ${Math.round(v * 75)}%, transparent)`, color: v > 0.6 ? "#fff" : undefined };
}
