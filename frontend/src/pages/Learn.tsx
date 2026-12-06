import { Fragment, useState } from "react";
import { Link } from "react-router-dom";
import { GLOSSARY, NextStep, PageHead, Plain, heat, inWords } from "../components";

/** Pairs for the warm-up quiz. `trap` explains why a shortcut-using model gets it wrong. */
const QUIZ = [
  { p: "The doctor near the lawyer saw the actor.", h: "The lawyer saw the actor.", g: "non_entailment",
    why: "It was the doctor who saw the actor; the lawyer was only standing nearby. Every word of the second sentence appears in the first, which is exactly the pattern a word-overlap shortcut falls for. Small models trained on MNLI usually answer 'yes' here." },
  { p: "A man is playing a guitar on stage.", h: "A man is playing an instrument.", g: "entailment",
    why: "A guitar is an instrument, so the first sentence guarantees the second. Here the meaning and the surface agree, so even a shortcut-using model tends to get it right, which is why ordinary test sets cannot tell the two apart." },
  { p: "If the senator called, the judge left.", h: "The judge left.", g: "non_entailment",
    why: "The first sentence only says what happens IF the senator called; it does not say the judge actually left. The second sentence is a whole phrase copied from inside the first, the trap the constituent shortcut falls for." },
];
const ANS: [string, string][] = [["entailment", "Yes, it must be true"], ["non_entailment", "No, not necessarily"]];

export default function Learn() {
  const [q, setQ] = useState("");
  const keys = Object.keys(GLOSSARY).filter(k => !q || (k + " " + GLOSSARY[k]).toLowerCase().includes(q.toLowerCase()));
  return (
    <div className="reveal">
      <PageHead eyebrow="Learn" title="The basics, in plain English"
        aside={<>No background needed. Seven short steps explain what the AI models here do, how they cheat, and how this platform catches them. After that comes a guide to reading every kind of chart on the site, and a searchable dictionary of every term.</>} />

      <div className="panel">
        <h3>Seven steps to understand this project</h3>
        <Step n={1} t="What is an AI language model?">
          <p>A program that has read a very large number of example sentences and learned patterns from them. It is not given rules; it picks them up from examples, a bit like a person learning a language by immersion instead of grammar lessons.</p>
          <p>That is its strength and its weakness: it learns <i>whatever pattern works on its examples</i>, including patterns that are only true by coincidence.</p>
        </Step>
        <Step n={2} t="What question do the models here answer?">
          <p>They read two sentences: a <b>premise</b> (the given fact) and a <b>hypothesis</b> (a claim). They answer: does the premise guarantee the hypothesis is true?</p>
          <p>There are three answers. <b>Entailment</b>: yes, it must be true. <b>Contradiction</b>: no, it must be false. <b>Neutral</b>: can't tell. Some tests merge the last two into "not entailment". Researchers call this task natural language inference (NLI).</p>
          <Quiz />
        </Step>
        <Step n={3} t="What is a shortcut?">
          <p>Imagine a student who notices that on practice tests, whenever all the words of a question appear in the reading passage, the answer is "true". They score well without reading carefully. On a real exam built to break that pattern, they fail.</p>
          <p>AI models do the same. The most common shortcut here: <i>"if every word of the hypothesis is in the premise, say entailment"</i>. It is right most of the time on ordinary data, so the model's score looks great. It is wrong whenever word order or structure changes the meaning.</p>
        </Step>
        <Step n={4} t="How does the platform catch a shortcut?">
          <p>It makes small, controlled <b>edits</b> to a sentence pair and checks whether the model's answer changes the way it should. Like a mechanic tapping one part at a time to find a rattle.</p>
          <p>Some edits should <b>not</b> change the answer: swapping one name for another, or adding an irrelevant sentence. Others <b>should</b>: adding "not", or swapping who did what. Each edit comes with a rule that says what the correct answer becomes. A wrong answer on an edit is a <b>failure</b>.</p>
        </Step>
        <Step n={5} t="How do we know the tests are fair?">
          <p>An automatic edit can go wrong: it might produce bad grammar, or change the meaning more than intended. So every edit is checked before it counts: grammar and edit rules, how natural it reads, whether the meaning stayed close, and a vote by three independent <b>judge</b> models on what the right answer is.</p>
          <p>Edits that fail these checks are thrown away. Only failures on edits that passed are counted against a model.</p>
        </Step>
        <Step n={6} t="How do we know WHICH shortcut caused a failure?">
          <p>Two kinds of evidence. First, <b>what the edit changed</b>: if the model only fails when we swap who did what, it ignores word order. Second, <b>which words the model relied on</b>: the platform deletes one word at a time and watches how much the model's confidence drops. If the answer collapses when shared words are removed, the model was leaning on word overlap.</p>
          <p>This is the "explainable AI" part. You can see it word by word in the <Link to="/playground">Playground</Link>: each word is shaded by how much the answer depended on it.</p>
        </Step>
        <Step n={7} t="Can the shortcut be removed?">
          <p>The platform retrains models in two ways that research has proposed, then runs the same tests again. One adds the kind of tricky edited examples the model failed on to its training. The other trains it next to a deliberately shortcut-only model, so it learns little from examples the shortcut can already solve.</p>
          <p>The answer, on the <Link to="/repair">Fix & re-test</Link> page: partly. A stronger model (DeBERTa, 88% on ordinary data) genuinely improves; a weaker one (BERT-small, 74%) mostly trades one kind of mistake for another.</p>
        </Step>
      </div>

      <div className="section-title">How to read the charts on this site</div>
      <div className="grid g2">
        <div className="panel">
          <h3>Percentages and "about 4 in 10"</h3>
          <p className="small">Most numbers are shares of a group: accuracy (share of right answers) or failure rate (share of tests failed). Hover any bar to see the number in words, e.g. 40% is shown as "{inWords(0.4)}".</p>
          <p className="small"><b>Chance</b> is what guessing would score: 50% when there are two possible answers, 33% with three. A model near chance on a test has learned nothing useful for it.</p>
        </div>
        <div className="panel">
          <h3>Heat maps</h3>
          <p className="small">Tables where the colour of a cell shows its size. Here darker red almost always means <b>more failures</b>, so look for the dark cells: those are the model's weak spots.</p>
          <table className="heat" style={{ maxWidth: 320 }}><tbody><tr>{[0, 0.2, 0.5, 0.8, 1].map(v => <td key={v} className="cell" style={heat(v)}>{Math.round(v * 100)}%</td>)}</tr></tbody></table>
        </div>
        <div className="panel">
          <h3>Ranges in brackets, like [31%, 49%]</h3>
          <p className="small">A <b>confidence interval</b>. A result measured on a few hundred examples is not exact; the true value very likely lies in this range. Narrow range: precise. Wide range: based on few examples, treat with care. If two models' ranges overlap a lot, they may not really differ.</p>
        </div>
        <div className="panel">
          <h3>"p = 0.003" and "significant"</h3>
          <p className="small">A <b>p-value</b> answers: if there were really no difference, how often would we see one this big just by luck? Below 0.05 (1 time in 20) is usually called <b>significant</b>, meaning probably real. Significant does not mean big; always look at the size of the difference too.</p>
        </div>
        <div className="panel">
          <h3>Highlighted words</h3>
          <p className="small">In the Playground, words are shaded by how much the model's answer depended on them. Darker means removing that word would change the model's confidence more.</p>
          <p className="small"><span className="wordheat"><span className="wh" style={{ background: "color-mix(in srgb, var(--c1) 15%, transparent)" }}>The</span> <span className="wh">doctor</span> <span className="wh">near</span> <span className="wh" style={{ background: "color-mix(in srgb, var(--c1) 80%, transparent)", color: "var(--bg)" }}>lawyer</span> <span className="wh">saw</span> <span className="wh" style={{ background: "color-mix(in srgb, var(--c1) 70%, transparent)", color: "var(--bg)" }}>actor</span></span></p>
          <p className="figcap">Here the answer rests on "lawyer" and "actor", the words shared with the hypothesis: a sign of the overlap shortcut.</p>
        </div>
        <div className="panel">
          <h3>The "i" and dotted words</h3>
          <p className="small">Hover or tap any <span className="info" style={{ marginLeft: 0 }}><span>i</span></span> or <span className="tipwrap term">dotted word</span> for a plain explanation. Green "In plain words" boxes explain each section; switch them off with <b>Plain English</b> in the top bar once you know your way around.</p>
        </div>
      </div>

      <div className="section-title">Dictionary of every term</div>
      <div className="panel">
        <input className="search" placeholder="Search terms, e.g. accuracy, shortcut, p-value…" value={q} onChange={e => setQ(e.target.value)} aria-label="Search the dictionary" />
        <Plain>Every technical word used on the site, explained without jargon. {keys.length} of {Object.keys(GLOSSARY).length} shown.</Plain>
        <dl className="terms" style={{ gridTemplateColumns: "190px minmax(0, 1fr)", marginTop: 12 }}>
          {keys.map(k => <Fragment key={k}><dt><b style={{ color: "var(--ink)" }}>{k}</b></dt><dd>{GLOSSARY[k]}</dd></Fragment>)}
        </dl>
      </div>
      <NextStep to="/playground" label="Try it yourself" why="Write two sentences, pick a model, and see which edits fool it and which words its answer leaned on." />
    </div>
  );
}

function Step({ n, t, children }: { n: number; t: string; children: React.ReactNode }) {
  return <div className="learn-step"><span className="n">{n}</span><div><h4>{t}</h4>{children}</div></div>;
}

function Quiz() {
  const [i, setI] = useState(0);
  const [pick, setPick] = useState<string | null>(null);
  const x = QUIZ[i];
  const link = `/playground?p=${encodeURIComponent(x.p)}&h=${encodeURIComponent(x.h)}&g=${x.g}`;
  return (
    <div className="quiz why" style={{ marginTop: 10 }}>
      <span className="k">Try it ({i + 1} of {QUIZ.length}): does the first sentence guarantee the second?</span>
      <div className="pair"><span className="k">Premise</span><span className="sent">{x.p}</span><span className="k">Hypothesis</span><span className="sent">{x.h}</span></div>
      <div>{ANS.map(([k, l]) => <button key={k} className={pick === k ? "primary" : ""} onClick={() => setPick(k)}>{l}</button>)}</div>
      {pick && <div className="res">
        <b style={{ color: pick === x.g ? "var(--good)" : "var(--bad)" }}>{pick === x.g ? "Right." : "Not quite."}</b> {x.why}
        <div style={{ marginTop: 6 }}><Link to={link}>See what real models answer →</Link>
          {i < QUIZ.length - 1 && <button style={{ marginLeft: 10 }} onClick={() => { setI(i + 1); setPick(null); }}>Next pair</button>}</div>
      </div>}
    </div>
  );
}
