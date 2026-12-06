# Improvement plan

This plan lists 50 ideas for improving Benchmark Forensics, argues briefly over which ones matter most,
and then describes the three picked for implementation now.

## Constraints

- CPU only and small models (prajjwal1 BERT ladder, DistilBERT); one full study takes hours.
- Course timeline: changes must land in days, not weeks, and must not break the 39 existing tests.
- The deck and report already quote numbers from `reports/results/`. A change must not silently move those numbers.

## What the last review found

1. RQ3: plain accuracy predicts ANLI error better (|ρ| = 0.86) than our distractor score (ρ = 0.74), on n = 9 models.
   We never test whether the diagnostic adds anything once accuracy is known.
2. RQ2: attribution recovers the planted shortcut for only 2 of 4 synthetic models.
3. RQ1: on MNLI, UCB does not beat the fixed order.
4. The dashboard shows one run at a time. The 18 showcase runs (9 models × 3 datasets) cannot be read side by side.
5. A long batch of CLI runs died when the session closed and had to be restarted by hand.
6. CLI runs only appeared in the dashboard after a server restart (fixed in `backend/app/main.py`).

## 50 ideas

**Science and statistics**
1. Partial correlation for RQ3: does the diagnostic predict held-out error after controlling for accuracy?
2. Leave-one-model-out check for RQ3, to find the single model driving a correlation.
3. Holm correction across the RQ3 tests.
4. Permutation test for RQ3 instead of the asymptotic p-value (n = 9 is small).
5. Pool HANS and MNLI scores for RQ3 to raise power.
6. Add more models (BERT-base, RoBERTa-base) to grow RQ3 beyond n = 9.
7. Report effect sizes (Cohen's h) next to failure rates.
8. Power analysis: how many models would RQ3 need?
9. Calibration of each model (ECE) and its link to shortcut reliance.
10. Seed variance for the per-run failure counts.

**Interventions (NLP)**
11. Subsequence intervention (HANS heuristic 2) via dependency subtrees.
12. Constituent intervention (HANS heuristic 3) using embedded clauses ("If ... then ...").
13. Synonym/hypernym substitution through WordNet (lexical semantics).
14. Quantifier swap (all ↔ some) with monotonicity-based labels.
15. Number/date perturbation (numerical reasoning).
16. Hypothesis-only probe (drop the premise) to measure annotation artifacts.
17. Word-order shuffle as a bag-of-words probe.
18. Typo/noise invariance test.
19. Back-translation paraphrase (needs a translation model; too slow on CPU).
20. Gender/name swap invariance (fairness slice).

**Validation**
21. Human review round with Cohen's κ between two annotators.
22. Make the judge a veto only for families where it agrees with the rules.
23. Calibrate the fluency threshold against human ratings.
24. Report rejection reasons per family in the dashboard.
25. Second judge model for majority voting.

**Selection (bandits)**
26. Thompson sampling policy.
27. Non-stationary UCB (sliding window), since failures dry up.
28. Explain why LinUCB ≈ UCB (context ablation).
29. Budget sweep curves (10%–100%) in one plot.

**Attribution (RQ2)**
30. Find why negation-cue and length-context synthetic models are mis-attributed.
31. Add a length/overlap probe so those shortcuts become visible.
32. Per-class F1 and a confusion matrix in the report.
33. Shapley-style attribution over intervention families.

**Dashboard and product**
34. Cross-run robustness matrix: model × intervention failure rates, pooled over runs, per dataset.
35. Leaderboard ranking models by robustness.
36. Download a run as a zip.
37. Per-example drill-down with a side-by-side diff of premise/hypothesis.
38. Show validation checks per example.
39. Live progress through server-sent events instead of polling.
40. Dark/light chart palettes checked for contrast.
41. Search over generated examples.
42. Shareable static HTML report per run.

**Engineering**
43. Resumable `batch` command: run a folder of configs, skip finished ones, survive interruptions.
44. GitHub Actions CI running the fast tests.
45. Docker image for one-command start.
46. Pre-commit with ruff.
47. Type checks (mypy) on `research/`.
48. Cache-hit statistics per run.
49. Config schema validation with clearer errors.
50. A `make demo` that prepares data, runs the showcase and starts the server.

## Debate (short)

- **Most value per hour.** Ideas 1, 34 and 43 each fix a weakness found in the review (1 → finding 1, 34 → finding 4,
  43 → finding 5). Each is small, needs no new model downloads, and can be tested offline.
- **Strong but too slow now.** 6 (bigger models) and 19 (back-translation) need large downloads and hours of CPU.
  11–12 (subsequence/constituent interventions) are the best NLP additions, but each needs careful label rules and
  validation work. They are next in line.
- **Nice but cosmetic.** 39–42 improve the look but do not change what the project can claim.
- **Overlap.** 2, 3 and 4 refine 1; 1 comes first. 30–31 depend on new interventions (11–12).
- **Risky for the deck.** Anything that recomputes RQ1/RQ2 changes quoted numbers. Idea 1 *adds* a field to RQ3
  and leaves the existing ones as they are.

## Picked for this round

### A. RQ3 incremental validity (idea 1)
- `research/evaluation/stats.py`: `partial_spearman(x, y, z)` — rank-transform, regress `z` out of `x` and `y`,
  correlate the residuals; t-test p-value with n − 3 degrees of freedom; bootstrap CI.
- `research/evaluation/studies.py`: factor the test loop into `validity_tests(rows, models)` and add
  `diagnostic_controlling_accuracy` to every test. `predictive_validity` uses it.
- `research/cli.py`: `rq3-refresh` recomputes the tests from the saved per-model rows, so the new field appears
  without rerunning the study. Existing `diagnostic` and `accuracy_only_baseline` values stay identical.
- `research/evaluation/report.py`: show the new column.
- Tests: partial correlation on synthetic data (a confounded pair drops toward 0; an independent signal survives).

### B. Cross-run robustness matrix (idea 34)
- `backend/app/main.py`: `GET /api/robustness?validation=full&failure_def=checklist` reads every completed run's
  `metrics.json` and pools `failure.k` / `failure.n` per (dataset, model, intervention) with Wilson CIs, plus
  pooled original/transformed accuracy. Runs with other validation or failure settings are kept apart, because
  pooling different definitions of "failure" would be wrong.
- `frontend/src/pages/Robustness.tsx`: a dataset switcher and a heatmap table (rows = models, columns =
  interventions, cell = failure rate with CI on hover), plus which runs fed it.
- Tests: endpoint pools two fake runs correctly and ignores unfinished runs and other settings.

### C. Resumable batch runs (idea 43)
- `research/cli.py`: `batch DIR` runs every `*.yaml` in name order and skips a config when a completed run with
  the same config already exists. Failures are logged and the batch moves on.
- Tests: a config whose finished run exists is skipped.

## Next round (not in this change)
11–12 (subsequence and constituent interventions), then 30–31 (fix the RQ2 misses), then 2–4 (RQ3 robustness
checks), then 44 (CI).

---

## v2

Second round, done after a literature review. The aim was to make the claims harder to argue with
while keeping the dashboard as it is. The v1 study is archived in `reports/results_v1/` and
`reports/RESULTS_v1.md`, so numbers already quoted elsewhere stay reproducible.

### What changed and why

| Weakness in v1 | v2 change | Source |
|---|---|---|
| All 5 real targets were small 2019 BERTs at chance on HANS, so RQ3 had no spread to explain | 7 more targets: DeBERTa-v3 xsmall/small/base (SNLI+MNLI), DeBERTa-v3-base (MNLI), DeBERTa-v3-base trained on ANLI, RoBERTa-large-MNLI, BART-large-MNLI. GPU inference in fp16 with LRU residency (`research/models/gpu.py`) | He et al. 2021; Liu et al. 2019; Lewis et al. 2020 |
| Single DistilRoBERTa judge shared the targets' overlap shortcut (18/161 agreement on role reversal) | Three-judge ensemble: DeBERTa-v3-large (MNLI/FEVER/ANLI/LingNLI/WANLI), RoBERTa-large (SNLI/MNLI/FEVER/ANLI), Qwen2.5-1.5B-Instruct zero-shot. **Reliability-weighted vote**: each judge's weight is its log-odds accuracy on a held-aside calibration set (MNLI dev-mismatched + HANS pairs outside the processed subset), `configs/judge_weights.json`. Per-judge reliability and κ reported | Nie et al. 2020; Liu et al. 2022 (WANLI); Nitzan & Paroush 1982 |
| Only one of the three HANS heuristics had its own intervention | `subsequence` and `constituent` families, plus `hypernym` (monotonicity, both directions) | McCoy et al. 2019; Geiger et al. 2020 |
| RQ3 at n = 9 with asymptotic p-values and no multiple-testing control | Permutation p (exact for n ≤ 8), Holm correction, leave-one-model-out range, real-models-only table, exclusion of models trained on the held-out set | — |
| Accuracy and failure rate only | Contrast consistency, ECE/Brier on original and transformed items, Cohen's h per family, confidence shift | Gardner et al. 2020; Guo et al. 2017 |
| No measure of dataset artifacts | Hypothesis-only TF-IDF baseline (100k MNLI train), competency-problem z-test, hypothesis-only probe of every target | Poliak et al. 2018; Gururangan et al. 2018; Gardner et al. 2021 |
| RQ2 recovered 2/4 planted shortcuts; diagnosis was purely behavioural | Occlusion (leave-one-word-out) evidence decides the cue categories; occlusion features in the classifier; Integrated Gradients study of failed vs passed tests | Li et al. 2016; Sundararajan et al. 2017 |
| UCB ≈ fixed on MNLI, unexplained | Thompson sampling, sliding-window UCB, oracle regret, and a "room for selection" measure (valid tests per sample vs per-sample budget) | Chapelle & Li 2011; Garivier & Moulines 2011 |
| Windows setup friction | Download script avoids the huggingface_hub symlink race (`max_workers=1` on Windows); `protobuf`/`sentencepiece` added; CUDA install documented | — |

### Tier 3: act on the diagnosis (done)

| Before | Now | Source |
|---|---|---|
| The framework stopped at a diagnosis | `research/debias/`: fine-tune each base model with (a) MNLI only, the equal-steps control, (b) counterfactual augmentation, a third of the data replaced by counterfactuals the framework's own interventions generated from MNLI *training* pairs and accepted by the full validator, with set-valued labels for non-entailment, (c) product of experts against a shortcut-only logistic regression on 11 overlap / negation / length features | Kaushik et al. 2020; Clark et al. 2019; He et al. 2019 |
| No evidence a diagnosis is actionable | Re-diagnosis on held-out data: full HANS (30k) by heuristic and label, MNLI dev, ANLI R1, and the study's own test suites (failure rate per family, contrast consistency, diagnosed categories); 3 seeds; item-level paired bootstrap against both the original model and the control | McCoy et al. 2019; Utama et al. 2020 |
| Leakage risk | Three disjoint MNLI-train slices (fine-tune / counterfactual source / bias model); nothing from the evaluation sets is trained on. Caveat: the counterfactual arm shares intervention *types* with the test suites, so full HANS is the fair test | — |

Dashboard: new Overview, Playground, Models and Fix & re-test tabs; fine-tuned checkpoints register as
target models and can be used in experiments and the Playground.

### Not done (next round)

* DISCO-style LLM-distilled counterfactuals as a further arm, and longer training budgets.
* A human annotation round (Cohen's κ) to estimate the precision of the judge ensemble.
* LLM-generated counterfactuals as an extra family, validated by the ensemble. The literature reports
  they are often not minimal, which is why the rule-based families were kept.
