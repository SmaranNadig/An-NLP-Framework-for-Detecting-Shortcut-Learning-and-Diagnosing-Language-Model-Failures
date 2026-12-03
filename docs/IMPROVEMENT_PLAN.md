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
