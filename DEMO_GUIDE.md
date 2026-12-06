# Benchmark Forensics: Demo Guide

A cheat sheet for presenting the project. It covers how to run it, the basic ideas, what each tab does, a demo script, the methodology, and what is new.

---

## 1. How to run it

Double-click **`run.bat`** in the project folder. After a few seconds a browser tab opens at **http://127.0.0.1:8000**. To stop the server, close the black window.

To run it by hand instead, open PowerShell in the project folder:

```powershell
.\.venv\Scripts\python -m uvicorn backend.app.main:app --port 8000
```

Then open http://127.0.0.1:8000.

To get a desktop shortcut, right-click `run.bat` and choose *Send to → Desktop (create shortcut)*.

If port 8000 is "already in use", the dashboard is already running in another window. Just open the link.

---

## 2. The basics, for someone who knows nothing

**What the AI does here.** The models do a task called **Natural Language Inference (NLI)**. They read two sentences:

- **Premise:** a given fact, for example *"The doctor near the lawyer saw the actor."*
- **Hypothesis:** a claim, for example *"The lawyer saw the actor."*

The model then answers one of three things:

- **Entailment:** the claim must be true.
- **Contradiction:** the claim must be false.
- **Neutral:** you can't tell.

**The problem: shortcuts.** Models score about 90% on the standard test (**MNLI**), but many of them cheat. They learn surface tricks that happen to work on the training data. The most common trick is *"if every word of the hypothesis appears in the premise, answer entailment."* In the example above every word matches, so the model says "yes". That is wrong: it was the doctor who saw the actor.

An analogy: a student who scores well on practice tests by pattern-spotting, then fails an exam designed to break that pattern.

**What this platform does about it:**

1. Takes a sentence pair.
2. Makes one small, controlled **edit**, such as swapping who did what or adding "not".
3. Checks that the edit is valid.
4. Asks the model again.
5. If the answer does not change the way it should, that is a **failure**.
6. The platform then names *which* shortcut caused the failure.
7. Finally, it tries to **retrain the shortcut away** and tests again.

---

## 3. What every tab does

| Tab | In one line | What to show |
|---|---|---|
| **Overview** | Home page: the problem in one example, headline numbers, and the four research questions with their answers. | Modern models score about 88–92% on MNLI but far lower on HANS "trap" sentences. |
| **Learn** | Seven plain-English steps, a three-question quiz, a guide to reading the charts, and a searchable dictionary of about 90 terms. | Do the quiz live. The "See what real models answer" link jumps to the Playground with that sentence pair. |
| **Playground** | Type any two sentences, pick a model, and see every edit, which ones fool it, and **why**. | The "Why this answer?" panel shades each word by how much the model relied on it. The shortcut check says whether the pair contains a known trap. |
| **Experiments** | Run a proper test on many sentence pairs with a fixed budget of model queries. Each finished run has an overview, its failures, a forensic explorer and human review. | Open a finished run, then use "Explain this answer" on a failure in the forensic explorer and look at each judge's vote. |
| **Compare** | Finished runs side by side: which model breaks on which edit. | The "weakest point" summary for each model. |
| **Robustness** | All runs pooled into one heat map of model × edit type, with confidence intervals. | Darker red means more failures. Point out the dark cells. |
| **Models** | A card for each model: what it is, what it was trained on, and its scores. | BERT models vs DeBERTa: older, smaller models fail far more. |
| **Findings** (Studies) | The full research study: 16 models, 10 seeds, the answers to RQ1–RQ3 with statistics. | The RQ1 chart: smart test selection finds about twice as many failures as random. |
| **Fix & re-test** | Retrains models to remove the shortcut, then runs every test again. | DeBERTa genuinely improves. BERT-small trades one mistake for another. |

Every page also has:

- green **"In plain words"** boxes,
- **ⓘ** icons and dotted words that explain themselves when you hover over them,
- a **Plain English** switch in the top bar to hide the boxes,
- a light/dark mode switch.

---

## 4. Demo script (about 10 minutes)

1. **Overview (1 min).** Read out the doctor/lawyer example and say: *"A 90% benchmark score doesn't mean the model understands. This platform proves it and diagnoses why."*
2. **Learn (1 min).** Scroll through the seven steps quickly. Answer the first quiz question, then click *"See what real models answer"*.
3. **Playground (3 min). This is the main demo.**
   - Pair: *"The doctor near the lawyer saw the actor."* / *"The lawyer saw the actor."* Model: **BERT-small**. Run it.
   - Show that the model answers entailment, which is wrong.
   - Open *Why this answer?*. The shaded words show it leaned almost entirely on the **shared words**, which is the overlap shortcut caught in the act.
   - Scroll to the edits table and show which edits fooled it. Expand one row to see its plain-language explanation.
   - Switch to a **DeBERTa** model and run it again. It does much better: modern models have fewer shortcuts.
4. **Experiments → open a finished run (1 min).** Show the failures, the forensic explorer, the three judges' votes, and the human-review tab. *"Every edit was checked by three independent AI judges before counting."*
5. **Robustness or Compare (1 min).** Show the heat map: *"This is where each model is weak."*
6. **Findings (1.5 min).** RQ1: the bandit finds about twice the failures for the same cost. RQ2: it names the right cause 85% of the time. RQ3: the diagnoses predict errors on other datasets.
7. **Fix & re-test (1.5 min).** *"We didn't stop at finding the problem. We retrained to fix it and tested again."* Show DeBERTa's gain and BERT-small's trade-off.

---

## 5. Methodology, from scratch

### 5.1 Data
- **MNLI**: 433k crowd-written sentence pairs across ten genres. It is the standard training and test set.
- **HANS** (McCoy et al., 2019): 30k template pairs built so that three shortcuts (lexical overlap, subsequence and constituent) always give the wrong answer. This is the stress test.
- **ANLI R1**: pairs written by people specifically to fool strong models. These are the hard cases.

### 5.2 Models
- **12 real models**, from small to large: BERT-tiny, mini, small and medium, DistilBERT, DeBERTa-v3 (xsmall, small and base), RoBERTa-large and BART-large.
- **4 synthetic "cheater" models**, each with one known, planted shortcut (overlap, negation word, length, word pairs). Because we know exactly why these fail, they serve as ground truth for checking the diagnosis.

### 5.3 Pipeline (Parse → Edit → Check → Choose → Re-test → Diagnose)

1. **Parse.** spaCy finds the subject, verb, object and negation in each sentence.
2. **Edit (interventions).** There are 8 controlled edit types. Each has a rule for what the correct answer becomes after the edit.
   - **Answer should stay the same:** entity substitution (swap a name), distractor (add an irrelevant sentence), passivization (active → passive voice), hypernym (*dog* → *animal*).
   - **Answer should change:** role reversal (swap who did what), negation (add "not").
   - **HANS-style traps:** subsequence and constituent.

   This idea comes from **CheckList** (Ribeiro et al., 2020) and **contrast sets** (Gardner et al., 2020).
3. **Check (validation).** An edit is thrown away unless it passes all of these:
   - grammar and edit-specific rules,
   - fluency (GPT-2 perplexity),
   - meaning similarity (sentence embeddings),
   - a **reliability-weighted vote of three independent judge models**: DeBERTa-v3-large, RoBERTa-large-ANLI and Qwen2.5-1.5B. A judge that has proved more accurate gets more say.

   This makes sure a model is never blamed for a broken test.
4. **Choose (adaptive selection).** Testing every edit on every sentence is expensive, so a **multi-armed bandit** decides which edit to try next, learning as it goes which edits reveal failures. We compared UCB1, LinUCB (which uses context), Thompson sampling and sliding-window UCB against random, fixed and a perfect-knowledge "oracle" baseline.
5. **Re-test.** The edited pair goes back to the model. A wrong answer on a validated edit is a **failure**.
6. **Diagnose (attribution).** The platform names the likely shortcut using two kinds of evidence:
   - **What the edit changed** (behavioural evidence).
   - **Which words the model relied on**, found with **explainable-AI** methods:
     - *Occlusion*: delete one word at a time and measure how much the model's confidence drops.
     - *Integrated Gradients*: a gradient-based word-importance score.

   A logistic-regression classifier combines both kinds of evidence.

### 5.4 Fix & re-test (debiasing)
- **Counterfactual augmentation** (Kaushik et al., 2020): add about 7,100 validated edited examples, generated by our own pipeline from MNLI training data, to the training set.
- **Product of experts** (Clark et al., 2019): train next to a "shortcut-only" model, so the real model learns little from examples the shortcut can already solve.
- **Control:** plain MNLI training for the same number of steps, so improvements are not just from training longer.
- **Scale:** 2 base models × 3 random seeds × 30k examples each.
- **Evaluation:** full HANS, MNLI and ANLI, and the diagnosis run again.

### 5.5 Statistics (to make sure the results are real, not luck)
- **Bootstrap 95% confidence intervals**, and **paired bootstrap** comparisons item by item.
- **Permutation tests**, with **Holm correction** for running many tests at once.
- **Spearman correlation**, plus **partial correlation** that holds accuracy fixed, to show a diagnosis is not just restating "this model is weaker".
- **Leave-one-model-out** checks, **Cohen's κ** for agreement between judges, and **calibration (ECE)**.
- **Annotation-artifact tests:**
  - a *hypothesis-only* baseline that gets 49% on MNLI without even reading the premise (chance is 33%), which shows the dataset itself leaks the answer;
  - Gardner et al.'s *competency-problem* test. For example, "no" and "never" strongly predict contradiction.

### 5.6 Engineering
- **Python research engine:** PyTorch and Hugging Face, running on GPU.
- **Backend:** FastAPI with a database and a job queue.
- **Frontend:** React and TypeScript dashboard.
- **Tests:** 78 automated tests.
- **Reproducibility:** every run is saved with its config, model versions and results.

---

## 6. Key results (numbers to quote)

| Question | Answer |
|---|---|
| **RQ1:** Does adaptive testing find failures faster? | **Yes.** The bandit finds **about 2× more failures per query** than random on HANS (+85% to +123% across models, p < 0.001), close to the oracle. On MNLI the gain is smaller (about +12%), because most MNLI pairs allow only 1–2 valid edits, so there is little to choose between. |
| **RQ2:** Can we name the shortcut? | **Largely.** With edit features plus occlusion evidence, the classifier reaches **0.85 macro-F1**, against 0.12 for a naive baseline. |
| **RQ3:** Do diagnoses predict errors elsewhere? | **Partly.** Among real models, constituent failures predict HANS constituent errors (ρ = 0.86) **even with accuracy held fixed** (partial ρ = 0.84). Role-reversal failures predict word-overlap errors (ρ = 0.84). |
| **RQ4:** Can the shortcut be trained away? | **Partly.** DeBERTa-xsmall: HANS 72% → about 77%, with hard "not entailed" cases 44% → 57%, and **no MNLI loss**. BERT-small: hard cases improve but entailed cases drop from 97% to 71% (product of experts), so it is a trade, not a fix. |
| Headline | Modern models score **88–92% on MNLI**, yet many fail most of the HANS constituent traps. A benchmark score alone hides this. |

---

## 7. Novelty (what is new compared with existing work)

1. **The full loop in one system: detect → validate → diagnose → fix → re-test.** Earlier work usually does one step: CheckList tests, HANS exposes a shortcut, debiasing papers fix it. Here the platform's own diagnosis generates the training data for the fix, and the same tests then measure whether the fix worked.
2. **Adaptive testing with bandits.** Instead of running every test exhaustively, the system learns which edits expose failures and finds about twice as many with the same budget.
3. **Validated failures.** Every edited sentence is checked by rules, fluency, meaning similarity and a reliability-weighted ensemble of three judges, so failures are trustworthy, not artefacts of bad edits.
4. **Diagnosis checked against ground truth.** Synthetic models with planted shortcuts let us measure how accurately the system names a cause. Most tools only assume their diagnosis is correct.
5. **Predictive validity with an accuracy control.** We test whether a diagnosis predicts errors on *independent* datasets beyond what plain accuracy already predicts.
6. **Explainable for non-experts.** Word-level explanations, a plain-English layer, and a Learn tab make the results understandable without an ML background.

---

## 8. Likely teacher questions

- **"Why not just use accuracy?"** Because a high score can come from shortcuts. HANS shows models at 90% on MNLI failing most of the trap sentences.
- **"How do you know your edits are correct?"** Rules, a fluency check, a meaning check and three independent judges, with uncertain edits discarded. There is also a human-review tab.
- **"Isn't the fix just training on the test?"** No. The counterfactuals come from MNLI *training* sentences, and the fair test is the full HANS set, which is built independently from templates. There is also a control that trains for the same number of steps.
- **"What are the limitations?"**
  - Failures are behavioural evidence, not proof of what happens inside the model.
  - RQ3 uses only 12–16 models, so its correlations are exploratory.
  - The fix helps strong models more than weak ones.
- **"What is a bandit?"** Like choosing between slot machines: keep trying the one that pays out, but sometimes explore the others. Here each "machine" is an edit type, and a "payout" is finding a failure.
