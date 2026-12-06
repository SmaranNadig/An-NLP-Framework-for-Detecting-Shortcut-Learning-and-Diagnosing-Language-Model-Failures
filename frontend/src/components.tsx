import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { createContext, Fragment, useContext, useState } from "react";
import { createPortal } from "react-dom";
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

/** Plain-language definitions used across pages. Hover or tap a <Term> or an "i" to see one.
 *  Written for someone with no background in AI or statistics. */
export const GLOSSARY: Record<string, string> = {
  // the task
  "model": "A computer program trained on many examples to answer a kind of question. Here: whether one sentence follows from another.",
  "NLI": "Natural language inference: the model reads two sentences and says whether the first one guarantees the second (entailment), rules it out (contradiction), or leaves it open (neutral).",
  "premise / hypothesis": "The two sentences being compared. The premise is the given fact; the hypothesis is the claim the model has to check against it.",
  "premise": "The first sentence: the fact the model is given.",
  "hypothesis": "The second sentence: the claim the model has to check against the premise.",
  "entailment": "The premise guarantees the hypothesis. 'A man plays guitar' entails 'A man plays an instrument'.",
  "neutral": "The premise neither guarantees nor rules out the hypothesis. 'Maria visited the museum' says nothing about whether she enjoyed it.",
  "contradiction": "The premise rules the hypothesis out. 'The door is open' contradicts 'The door is closed'.",
  "non-entailment": "Anything that is not entailment: neutral or contradiction. HANS uses just these two answers.",
  "label": "The answer for a sentence pair: entailment, neutral or contradiction.",
  "gold label": "The correct answer, decided by people or by a rule, that the model's answer is checked against.",
  "probability": "How sure the model is about each possible answer, from 0% to 100%. They add up to 100%; the biggest one is its answer.",
  "confidence": "The probability the model gives to the answer it chose. High confidence on a wrong answer is a warning sign.",
  // the problem
  "shortcut": "A surface pattern a model uses instead of meaning. Example: 'every word of the hypothesis is in the premise, so it must be true'. It works on most training examples, which is why models learn it, but it fails when the pattern and the meaning disagree.",
  "word-overlap shortcut": "Answering 'entailment' whenever all the words of the hypothesis appear in the premise, without checking who did what.",
  "subsequence shortcut": "Answering 'entailment' whenever the hypothesis is a chunk copied word for word from the premise.",
  "constituent shortcut": "Answering 'entailment' whenever the hypothesis is a complete phrase inside the premise, even under words like 'if' or 'someone said that'.",
  "negation shortcut": "Answering 'contradiction' whenever a word like 'not' appears, whatever the sentence means.",
  // datasets
  "dataset": "A collection of sentence pairs with known correct answers, used to train or test models.",
  "benchmark": "A standard dataset everyone tests on, so scores can be compared. A high benchmark score does not prove understanding.",
  "HANS": "A test set built so the word-overlap, subsequence and constituent shortcuts all give the wrong answer on half of it (McCoy et al., 2019). Guessing scores 50%.",
  "MNLI": "Multi-Genre NLI: 433,000 sentence pairs written by people. Most models here learned from it. Scores on it are the 'normal' accuracy.",
  "ANLI": "Adversarial NLI: pairs written by people on purpose to fool strong models. A hard robustness test.",
  "held-out": "Data the model never saw during training. Only results on held-out data say anything about real ability.",
  // the method
  "intervention": "A small, controlled edit to a sentence pair (swap who did what, add 'not', add an irrelevant clause...), with a rule that says what the correct answer becomes.",
  "edit": "Same as intervention: one small, controlled change to a sentence pair.",
  "label rule": "The rule that says what the correct answer becomes after an edit. Example: adding 'not' to a true hypothesis makes it a contradiction.",
  "invariance test": "The edit should NOT change the answer (e.g. renaming a person, or adding an irrelevant sentence). Changing the answer is a failure.",
  "directional test": "The edit SHOULD change the answer in a known way (e.g. adding 'not'). Not changing it is a failure.",
  "MFT": "Minimum-functionality test: a new pair with a known answer that checks one basic skill, like 'a chunk of a sentence is not automatically true'.",
  "validation": "Automatic checks that an edited sentence is grammatical, still makes sense, and has the right expected answer. Edits that fail are thrown away so they cannot count against the model.",
  "accepted": "The edit passed every validity check, so a wrong answer on it counts as a real failure.",
  "flagged": "The edit passed the hard checks but a judge disagreed with its expected answer. Kept, but shown so a person can double-check it.",
  "rejected": "The edit failed a validity check (ungrammatical, meaning drifted, or the label is doubtful). It is thrown away.",
  "fluency": "How natural the edited sentence reads, scored by a small language model. Very unnatural edits are rejected.",
  "meaning check": "Compares the edited sentence with the original to make sure the edit did not change more than intended.",
  "judge": "A separate, strong AI model that double-checks each edit's expected answer. Judges are never the models being tested.",
  "judge ensemble": "Three independent judge models that vote on each edit's expected answer. More reliable judges get bigger votes.",
  "validated failure": "A wrong answer on an edit that passed every validity check. Only these count; failures on broken edits are discarded.",
  "failure": "The model gave the wrong answer on a valid edit: it changed its answer when it should not, or did not change it when it should.",
  "failure rate": "Out of all valid edits of one kind, the share the model got wrong. 40% means about 4 in 10.",
  "diagnosis": "The platform's best guess at WHICH shortcut caused a failure, based on what the edit changed and which words the model relied on.",
  "attribution": "Working out which cause (shortcut) is behind a failure. Also used for which words a decision depended on.",
  "word reliance": "How much the model's answer depends on each word. Found by deleting one word at a time and seeing how much the model's confidence drops.",
  "occlusion": "Remove one word at a time and ask the model again; the bigger the drop in confidence, the more the answer relied on that word.",
  "Integrated Gradients": "A method that looks inside a neural network and credits each word with part of the decision.",
  "synthetic model": "A hand-written rule (not AI) with one known shortcut built in. Since we know what it does, it checks whether the diagnosis names the right cause.",
  "target model": "A model being tested.",
  // budgets and selection
  "query": "One question sent to the model being tested. Testing costs are counted in queries.",
  "budget": "The maximum number of queries an experiment may use. Like a fixed number of questions in an exam.",
  "policy": "The strategy that decides which edit to try next.",
  "bandit": "A learning strategy that notices which edits tend to expose failures and tries those more often, like a gambler learning which slot machine pays.",
  "UCB": "A bandit strategy: try the edit with the best record so far, plus a bonus for edits tried only a few times.",
  "LinUCB": "UCB that also looks at features of the sentence pair to guess which edit will work on it.",
  "Thompson sampling": "A bandit strategy that picks edits at random in proportion to how likely each is to be the best.",
  "oracle": "A cheating strategy that already knows which edits fail. No real strategy can beat it; it marks the best possible score.",
  "regret": "How many failures a strategy missed compared with the oracle. Lower is better.",
  "discovery efficiency": "Unique validated failures found per query. Higher means finding problems is cheaper.",
  "ablation": "Turning off one part of the system to see how much it mattered.",
  // statistics
  "accuracy": "The share of questions the model answers correctly. 75% means 3 in 4.",
  "chance": "The score from guessing. With two possible answers chance is 50%, with three about 33%. A score near chance means the model has not learned anything useful for that test.",
  "95% CI": "Confidence interval: the range the true value very likely lies in. A narrow range means the number is precise; a wide range means it rests on few examples.",
  "p-value": "How likely a difference this big would appear by luck alone. Below 0.05 (5%) is usually taken as a real difference.",
  "significant": "Unlikely to be luck (p below 0.05). It does not mean large or important, only that it is probably real.",
  "paired bootstrap": "A way to test whether two models really differ: compare them on the exact same questions, then resample those questions thousands of times to see how often the difference holds.",
  "seed": "The starting point of the random choices in training. Training the same way with different seeds shows how much results vary by luck.",
  "macro-F1": "A 0-to-1 score for how well categories are recognised, averaging all categories equally so rare ones count as much as common ones. 1 is perfect.",
  "Spearman ρ": "Rank correlation from −1 to 1. Near 1: the models that fail our test more also fail the other dataset more. Near 0: no relationship.",
  "partial ρ": "The correlation left after removing what plain accuracy already explains. Shows whether a test adds new information.",
  "Holm correction": "When many tests are run at once, some look significant by luck. This raises the bar so those are not reported as findings.",
  "contrast consistency": "Share of sentence pairs where the model is right on the original AND on every edited version. Strict: one slip and the pair counts as inconsistent.",
  "ECE": "Calibration error: the gap between how sure the model says it is and how often it is actually right. 0 is perfect; a model that says 90% but is right 60% of the time is badly calibrated.",
  "calibration": "Whether the model's confidence matches its real accuracy. Well calibrated: when it says 80%, it is right about 80% of the time.",
  "Cohen's h": "Size of a change in accuracy. 0.2 small, 0.5 medium, 0.8 large.",
  "heat map": "A table where colour shows size: darker cells are bigger numbers (here, usually more failures).",
  // fixing
  "fine-tuning": "Training an existing model a bit more on new examples to change its behaviour.",
  "debiasing": "Training methods meant to make a model stop relying on a shortcut.",
  "counterfactual": "A 'what if' version of an example with one thing changed and the answer updated to match. Training on them shows the model which changes matter.",
  "counterfactual augmentation": "Adding counterfactual examples to the training data so the model sees cases where the shortcut gives the wrong answer.",
  "product of experts": "Training the model alongside a deliberately shortcut-only model, so it learns little from examples the shortcut already explains and more from the rest.",
  "control": "A comparison condition that gets everything except the thing being tested, here the same amount of extra training without debiasing. It rules out 'it just trained longer'.",
  "baseline": "The starting point to compare against: here, the model before any extra training.",
};

/** Plain explanation of each diagnosis category, for people who do not know the jargon. */
export const CATEGORY_PLAIN: Record<string, string> = {
  lexical_overlap_shortcut: "Word-overlap shortcut: it saw the same words in both sentences and assumed the meaning matched.",
  subsequence_shortcut: "Subsequence shortcut: it treated a chunk copied from the premise as automatically true.",
  constituent_shortcut: "Constituent shortcut: it treated a phrase inside the premise as true even though the premise only reported or supposed it.",
  syntactic_role_failure: "Who-did-what failure: it ignored which person did the action and which one received it.",
  negation_failure: "Negation failure: it mishandled a 'not' or similar word.",
  irrelevant_context_sensitivity: "Distracted by irrelevant text: adding words that change nothing made it change its answer.",
  paraphrase_inconsistency: "Paraphrase failure: it gave a different answer to the same meaning said another way.",
  entity_failure: "Name/occupation failure: swapping a name or job for another changed its answer when it should not have.",
  lexical_semantics_failure: "Word-meaning failure: it got wrong how a general word ('person') relates to a specific one ('doctor').",
};

/** What each edit does, in words a newcomer understands, and why the expected answer follows. */
export const EDIT_PLAIN: Record<string, string> = {
  role_reversal: "Swaps who did what (\"the doctor saw the actor\" → \"the actor saw the doctor\"). Same words, different meaning, so the answer should change.",
  negation: "Adds \"not\" to the hypothesis. If the original was guaranteed true, the negated version must be false.",
  distractor: "Adds a sentence that is always true and says nothing new. The answer should stay exactly the same.",
  entity_substitution: "Swaps a name or job for another one in both sentences. Nothing about the logic changes, so the answer should stay the same.",
  passivization: "Says the same thing in the passive voice (\"X saw Y\" → \"Y was seen by X\"). Same meaning, so the same answer.",
  subsequence: "Builds a hypothesis by copying a chunk of the premise that is NOT actually claimed (e.g. \"the lawyer saw the actor\" from \"the doctor near the lawyer saw the actor\").",
  constituent: "Wraps the premise in \"someone suspected that …\" or \"if …\". The premise no longer states it as fact, so it can no longer guarantee the hypothesis.",
  hypernym: "Replaces a specific word with a general one (\"doctor\" → \"person\") on one side. General → specific is not guaranteed, so the answer changes.",
};

/** "about 4 in 10": a natural-frequency reading of a proportion, which non-specialists find easier than percentages. */
export function inWords(v: number | null | undefined) {
  if (v == null || isNaN(v)) return "";
  if (v >= 0.995) return "all or nearly all";
  if (v <= 0.005) return "none or almost none";
  if (v < 0.095) return `about ${Math.max(1, Math.round(v * 100))} in 100`;
  return `about ${Math.round(v * 10)} in 10`;
}

/* ---------- plain-English mode ---------- */
const PlainCtx = createContext<{ on: boolean; set: (b: boolean) => void }>({ on: true, set: () => {} });
export function PlainProvider({ children }: { children: React.ReactNode }) {
  const [on, setOn] = useState(() => localStorage.getItem("plain-english") !== "off");
  const set = (b: boolean) => { localStorage.setItem("plain-english", b ? "on" : "off"); setOn(b); };
  return <PlainCtx.Provider value={{ on, set }}>{children}</PlainCtx.Provider>;
}
export const usePlain = () => useContext(PlainCtx);
export function PlainToggle() {
  const { on, set } = usePlain();
  return <button className={`plain-toggle${on ? " on" : ""}`} onClick={() => set(!on)} aria-pressed={on}
    title="Show or hide the plain-English explanations on every page">{on ? "Plain English: on" : "Plain English: off"}</button>;
}

/** "In plain words" box: a no-jargon explanation of the panel it sits in. Hidden when Plain English is off. */
export function Plain({ children, title = "In plain words" }: { children: React.ReactNode; title?: string }) {
  const { on } = usePlain();
  if (!on) return null;
  return <div className="plain"><span className="k">{title}</span><div>{children}</div></div>;
}

/** Hover / focus / tap popover rendered at the top level, so table scroll areas cannot clip it. */
export function Tip({ text, children, className = "" }: { text: React.ReactNode; children: React.ReactNode; className?: string }) {
  const [pos, setPos] = useState<{ x: number; y: number; up: boolean } | null>(null);
  if (!text) return <>{children}</>;
  const show = (e: React.SyntheticEvent<HTMLElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const up = r.bottom > window.innerHeight - 160;
    setPos({ x: r.left + r.width / 2, y: up ? r.top : r.bottom, up });
  };
  const left = pos ? Math.min(Math.max(pos.x - 150, 8), window.innerWidth - 308) : 0;
  return (
    <span className={`tipwrap ${className}`} tabIndex={0} onMouseEnter={show} onFocus={show} onMouseLeave={() => setPos(null)} onBlur={() => setPos(null)}
      onClick={e => { e.stopPropagation(); if (pos) setPos(null); else show(e); }}>
      {children}
      {pos && createPortal(<div className="tipbox" role="tooltip" style={{ left, top: pos.up ? undefined : pos.y + 6, bottom: pos.up ? window.innerHeight - pos.y + 6 : undefined }}>{text}</div>, document.body)}
    </span>
  );
}

/** Small "i" that explains the thing next to it. Pass a glossary key (k) or free text. */
export function Info({ k, text }: { k?: string; text?: React.ReactNode }) {
  const t = text ?? (k ? GLOSSARY[k] : null);
  if (!t) return null;
  return <Tip text={k && !text ? <><b>{k}</b>: {t}</> : t} className="info"><span aria-label="explain">i</span></Tip>;
}

/** Table header cell with an explanation on hover/tap. */
export function Th({ children, k, text, num }: { children?: React.ReactNode; k?: string; text?: React.ReactNode; num?: boolean }) {
  return <th className={num ? "num" : undefined}>{children}{(k || text) && <Info k={k} text={text} />}</th>;
}

/** Words of a sentence, shaded by how much the model's answer relied on each one (occlusion). */
export function WordHeat({ words, side, max }: { words: { side: string; word: string; weight: number }[]; side: string; max: number }) {
  const m = max > 1e-6 ? max : 1;
  return (
    <span className="wordheat">{words.filter(w => w.side === side).map((w, i) => {
      const a = Math.max(0, w.weight) / m;
      const tip = w.weight > 0.005 ? `Removing "${w.word}" lowers the model's confidence in its answer by ${Math.round(w.weight * 100)} points.`
        : w.weight < -0.005 ? `Removing "${w.word}" would make the model more sure of its answer (+${Math.round(-w.weight * 100)} points): this word pulls slightly the other way.`
        : `Removing "${w.word}" barely changes the answer.`;
      return <Fragment key={i}><Tip text={tip}><span className="wh" style={{ background: a > 0.02 ? `color-mix(in srgb, var(--c1) ${Math.round(15 + a * 70)}%, transparent)` : undefined, color: a > 0.55 ? "var(--bg)" : undefined }}>{w.word}</span></Tip>{" "}</Fragment>;
    })}</span>
  );
}

/** Inline jargon with a hover/tap definition. */
export function Term({ t, children }: { t: keyof typeof GLOSSARY | string; children?: React.ReactNode }) {
  return <Tip text={GLOSSARY[t] ? <><b>{t}</b>: {GLOSSARY[t]}</> : null} className="term">{children ?? t}</Tip>;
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
        <Tooltip formatter={(v: number) => `${pct(v)} (${inWords(v)})`} contentStyle={TIP} cursor={{ fill: "var(--panel-2)" }} />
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
        <Tooltip formatter={(v: number) => percent ? `${pct(v)} (${inWords(v)})` : v.toFixed(3)} contentStyle={TIP} cursor={{ fill: "var(--panel-2)" }} />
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

/** Colour key for heat maps. */
export function HeatLegend({ what = "failure rate" }: { what?: string }) {
  return <span className="heat-legend">0%<i />100% {what} · darker = worse</span>;
}

/** Heat-map cell whose hover text reads the number back as a sentence. */
export function HeatCell({ v, k, n, who, what, extra }: { v: number | null | undefined; k?: number; n?: number; who: string; what: string; extra?: string }) {
  if (v == null || !n) return <td className="cell muted">—</td>;
  const text = <>{who} was fooled by <b>{Math.round(v * 100)}%</b> of {what} tests ({inWords(v)}){k != null ? `: ${k} of ${n}` : ""}.{extra ? ` ${extra}` : ""}</>;
  return <td className="cell" style={heat(v)}><Tip text={text}>{Math.round(v * 100)}%</Tip></td>;
}

/** Background colour for a heat-map cell: darker red = higher value (usually more failures). */
export function heat(v: number | null | undefined) {
  if (v === null || v === undefined) return {};
  return { background: `color-mix(in srgb, var(--bad) ${Math.round(v * 75)}%, transparent)`, color: v > 0.6 ? "#fff" : undefined };
}
