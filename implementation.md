# Benchmark Forensics — Implementation Guide

## 1. Purpose

Build a reproducible NLP research framework that probes whether benchmark performance reflects task-relevant language understanding or shortcut behavior. The system evaluates original examples, generates controlled linguistic interventions, validates those interventions, re-evaluates models, and reports evidence of behavioral failures.

The central research question is whether adaptive, cost-aware intervention selection discovers more **validated** failures per model query than fixed or random testing, and whether the resulting diagnoses predict failures on held-out examples. A prediction change is behavioral evidence; it does not by itself establish the model's internal reasoning or prove benchmark contamination.

## 2. Product outcome

A researcher should be able to select a dataset and task-compatible model, configure intervention types and an evaluation budget, run an experiment, inspect paired original/transformed examples, compare robustness results, and export reproducible results as JSON or CSV.

The final platform comprises:

- A Python research pipeline for dataset ingestion, inference, interventions, validation, selection, diagnosis, and metrics.
- An API and queued job runner for long-running experiments.
- PostgreSQL-backed experiment metadata and results, with large artifacts stored as versioned files.
- A React dashboard for experiment setup, progress, analysis, case inspection, model comparison, and exports.
- Reproducible configurations, baseline comparisons, and a curated human-reviewed diagnostic set.

## 3. Delivery scope

### Initial research MVP

Build the core research loop before polishing the web interface:

- Primary task: Natural Language Inference (NLI).
- Initial benchmark: HANS, with a suitable labeled NLI development/evaluation set for baseline checks. Add ANLI for held-out/generalization evaluation in the research phase.
- Initial models: two task-fine-tuned NLI checkpoints with pinned revisions; start with lightweight DistilBERT and a BERT- or RoBERTa-base comparison where compatible checkpoints are available.
- Initial controlled interventions: role reversal, negation, irrelevant-context insertion, and entity substitution. Implement deterministic templates first.
- Validate transformed text and expected labels; support accepted, rejected, and uncertain outcomes, plus human review records.
- Compare standard benchmark evaluation, fixed intervention testing, random selection, and a first UCB-based adaptive selector under equal target-model query budgets.
- Produce example-level evidence and core robustness/discovery metrics.

Use small subsets (300–500 original examples) to establish the pipeline, then expand toward the report's proposed 2,000–3,000 examples and 3–5 valid transformations per example as compute and validation capacity allow. Dataset subset sizes are project settings, not official dataset sizes.

### Later research and platform extensions

- Add SST-2 sentiment and DynaSent to test generalization beyond NLI; consider PAWS as an optional paraphrase-identification task.
- Add paraphrase, word-order, distractor, and number-modification intervention families after controlled transformations are reliable.
- Add contextual selection after the global UCB baseline; compare with fixed, random, and non-contextual policies.
- Train and evaluate interpretable failure-attribution models using human-labeled diagnostic cases. Consider logistic regression first and gradient-boosted trees only when justified by results.
- Complete the dashboard, queued orchestration, cross-model analysis, exports, and reproducibility package.
- Treat white-box or contamination analysis as optional research extensions. Do not infer contamination from behavioral anomalies alone.

## 4. Architecture and module responsibilities

Use a modular Python research package, a FastAPI orchestration/API layer, PostgreSQL for relational experiment data, and a React/TypeScript/Vite dashboard. Long-running work runs in background jobs (Celery + Redis as proposed in the source brief). Docker Compose should provide a reproducible local development setup.

| Component | Responsibility |
| --- | --- |
| Dataset manager | Load supported benchmarks, normalize records, preserve original labels/splits/provenance, assign canonical IDs. |
| Model adapters | Load local Hugging Face models or optional API-backed models; standardize labels, confidence/probability outputs, inference settings, and latency. |
| Intervention generator | Produce documented transformations and expected behavioral relation (invariance, directional, or minimum-functionality test). |
| Validator | Check grammar/meaning, intended edit, semantic relationship, transformed label, ambiguity, and human adjudication; allow uncertain/rejected. |
| Selector | Choose the next intervention within a query budget; begin with random, fixed, and UCB policies, then add contextual selection. |
| Evaluation pipeline | Baseline inference, transformed inference, feature extraction, metrics, caching, checkpointing, and recovery. |
| Diagnosis | Produce multi-label candidate failure categories, scores, evidence, and verification status; compare rules with supervised models. |
| Reporting/API | Queue and track experiments, expose results, and generate reproducibility metadata and exports. |
| Dashboard | Configure experiments, show progress and comparisons, and inspect example-level evidence. |

Suggested source layout, adapted from the brief:

```text
backend/app/                 FastAPI routes, schemas, services, database, workers
research/ingestion/          Dataset loading and label mapping
research/models/              Model adapter interface and implementations
research/interventions/       Individual controlled intervention families
research/validation/          Semantic, label, and quality validation
research/selection/           Fixed, random, UCB, and contextual policies
research/diagnosis/           Feature extraction and failure attribution
research/evaluation/          Metrics, statistics, baselines, and ablations
research/pipeline.py          End-to-end experiment workflow
frontend/src/                 Dashboard components, pages, charts, API, types
configs/                      Dataset, model, and experiment configurations
data/                         Local raw, processed, generated, and annotation data
experiments/                  Baseline, adaptive, and ablation run manifests
reports/                      Generated figures and exports
docs/                         Methodology, annotation guidance, reproducibility
```

Keep dataset files, model weights, and large experiment outputs out of Git. Store their versions, provenance, paths, and content hashes.

## 5. Canonical data and experiment records

Every dataset example must normalize to a common record while retaining task-specific fields:

```json
{
  "sample_id": "nli_001",
  "task": "nli",
  "premise": "The doctor examined the patient.",
  "hypothesis": "The patient examined the doctor.",
  "gold_label": "non_entailment",
  "dataset": "hans",
  "dataset_version": "pinned-version",
  "split": "evaluation",
  "parent_sample_id": null
}
```

Single-text tasks use `text` instead of premise/hypothesis. Preserve the source label and label mapping explicitly; never silently collapse three-class NLI labels to binary. For HANS binary evaluation, explicitly map contradiction and neutral to non-entailment when using a three-class checkpoint.

Represent each transformed case with its parent sample, intervention type/configuration, transformed input, expected relation, expected label (when validated), validation state/method/confidence, and annotation/adjudication references. Record predictions with model/checkpoint/tokenizer revisions, probabilities where available, latency, and inference parameters. Record each adaptive attempt's chosen action, selection probability, validity, cost, reward, and query-budget accounting.

The relational store should include datasets, samples, models, experiments/configurations, transformations/intervention attempts, validation records, predictions, annotations, diagnoses, metrics, and artifact references. Use JSONB for flexible model responses and feature metadata; store large snapshots and exports as versioned files with hashes.

## 6. End-to-end execution flow

1. **Create experiment.** Validate task/model compatibility, selected dataset split, intervention families, policy, random seed, and query budget. Persist configuration and software/model versions.
2. **Load dataset.** Normalize records, assign stable IDs, retain provenance and splits, and enforce sample-family grouping for future train/validation/test splits.
3. **Run baseline.** Evaluate original examples and save predictions, confidence/probabilities, latency, and baseline metrics.
4. **Generate interventions.** Produce candidates with explicit type and expected behavior. Support invariance, directional, and minimum-functionality tests.
5. **Validate candidates.** Apply deterministic checks first, then NLI/embedding and optional independent LLM checks. Automated judgments are fallible; permit human review and uncertain/rejected cases. Only accepted, label-validated candidates count as eligible tests or validated failures.
6. **Select and evaluate.** Under the configured policy and remaining budget, choose candidates, run the same target model configuration, cache identical inference requests, and save all outcomes. Rejected attempts and unsuccessful generation still contribute to disclosed overhead and budget accounting as specified by the experiment protocol.
7. **Extract features and diagnose.** Compare original/transformed correctness and predictions; compute confidence changes, semantic/NLI relation, lexical overlap, syntactic displacement, intervention type, validation confidence, and cross-model agreement when available. Emit candidate multi-label diagnoses with evidence and a verification status such as `behavioral_evidence_only`.
8. **Aggregate and report.** Calculate metrics by model, dataset, intervention, and diagnostic category; preserve partial results for cancelled/failed jobs and distinguish them from completed runs.
9. **Export.** Provide JSON/CSV for metrics, examples, validation, diagnoses, and the configuration needed to reproduce the run.

### Adaptive selection

Start with a non-contextual UCB policy to provide a simple exploration-versus-exploitation baseline. For intervention `j`, use the brief's score:

```text
UCB_j = mean_reward_j + c * sqrt(log(t + 1) / n_j)
```

Reward only new, validated failures; include configurable inference/validation cost and redundancy penalties. Track action selection probabilities. Then implement a contextual policy using features such as task, sentence length, original prediction/confidence, syntactic properties, and prior intervention outcomes. Do not begin with a more complex reinforcement-learning system.

Production execution must handle duplicate candidates, invalid candidates, retries/timeouts, early stopping, cancellation, label preservation, caching, and budget enforcement. Keep development/tuning data separate from held-out evaluation data.

### Failure attribution

Initial candidate categories from the brief:

- Lexical-overlap shortcut.
- Negation handling failure.
- Syntactic-role misunderstanding / role reversal.
- Irrelevant-context sensitivity.
- Paraphrase inconsistency.
- Entity or numerical reasoning failure.
- Unclassified or ambiguous failure.

Allow multiple plausible categories. Begin with explicit rules as a baseline. For supervised attribution, use an interpretable classifier trained on human-labeled examples and compare against rules and prediction-change-only features. Do not call scores calibrated probabilities unless calibration is evaluated. A transformation category alone is not proof that the model relies on that shortcut.

## 7. API and dashboard

Suggested FastAPI endpoints:

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/datasets` | GET | List available benchmarks. |
| `/api/datasets/import` | POST | Import and validate a dataset. |
| `/api/models` | GET | List compatible models. |
| `/api/experiments` | POST | Create and queue an experiment. |
| `/api/experiments/{id}` | GET | Read configuration and status. |
| `/api/experiments/{id}/metrics` | GET | Retrieve aggregate metrics. |
| `/api/experiments/{id}/failures` | GET | Query diagnosed failures. |
| `/api/experiments/{id}/examples` | GET | Retrieve original/transformed cases and evidence. |
| `/api/experiments/{id}/report` | GET | Retrieve report/export metadata. |
| `/api/experiments/{id}/cancel` | POST | Request job cancellation. |

Queue long-running evaluations rather than holding HTTP requests open. Keep partial results after failure/cancellation and label the run status accurately.

Dashboard views should include:

- Experiment setup: datasets, models, interventions, policy, budget, and seed.
- Live progress: originals processed, candidates generated/rejected, validated cases, model queries, and cost.
- Robustness overview: baseline vs transformed accuracy and failure rates by intervention.
- Forensic case explorer: original and transformed text, expected relation/label, model outputs, validation status, and diagnostic evidence.
- Cross-model comparison and discovery-versus-query-budget curves.
- Export of results and reproducibility metadata.

Use confusion matrices, grouped per-intervention charts, failure heatmaps, and discovery curves as appropriate. Do not collapse results into one opaque trustworthiness score.

## 8. Evaluation and research protocol

### Core metrics

- Baseline accuracy on original examples.
- Accuracy on accepted, label-validated transformed examples.
- Robustness accuracy drop, comparing matched parent samples.
- Invariance violation rate for validated invariance tests.
- Directional-test failure rate for validated label-changing tests.
- Failure discovery efficiency: unique validated failures divided by total target-model queries; publish deduplication rules and separately report generation/validation overhead.
- Diagnostic attribution: macro/per-category F1, precision, recall, confusion matrix, and calibration error/Brier score only where probabilities are supported.
- Predictive validity: test whether diagnostic scores predict performance on an independently constructed held-out challenge set; report a suitable metric (for example, Spearman correlation) and confidence intervals.

Use paired bootstrap confidence intervals or appropriate paired tests for models evaluated on the same examples. Repeat stochastic generation and adaptive selection across seeds; report mean and variance. Compare methods at equal target-model query budgets, and also disclose wall-clock time and compute cost.

Required comparison methods: standard benchmark evaluation, fixed templates, random selection, CheckList-style behavioral tests, CLEAN–EVAL-inspired transformations, non-contextual bandit, and rule-based diagnosis. Prioritize a feasible subset for the MVP, then complete the research comparison.

Essential ablations: remove adaptive selection, semantic validation, structural features, confidence information, history, diversity reward, and contextual features (replace with a global policy). Include human-annotated diagnostic cases and controlled synthetic shortcut-dependent models as ground truth checks; self-generated labels alone are not sufficient evidence of diagnostic reliability.

### Data separation

Tune transformations, thresholds, features, and policies on development data. Freeze the pipeline before final held-out evaluation. Keep all transformations of a parent sample in one partition to prevent sibling leakage. Preserve official splits and do not tune against official test labels. Test transfer across sample families, models, datasets, and transformation generators where feasible.

## 9. Milestones and acceptance criteria

| Milestone | Deliverable | Acceptance criteria |
| --- | --- | --- |
| M1 — Baseline evaluator | Dataset loader and model adapters | Reproducible predictions and metrics on two datasets; exact model revisions, label maps, and configuration recorded. |
| M2 — Intervention engine | At least four controlled transformations | Each candidate records parent, intervention, expected relation, and transformed input; unit-level validity checks documented. |
| M3 — Validation | Semantic/label validation workflow | Accepted/rejected/uncertain outcomes supported; human-reviewed quality estimate available; invalid candidates excluded from validated-failure reward. |
| M4 — Adaptive selector | Fixed-budget policy comparison | Random and UCB runs use equal target-model query budgets; selection actions, rewards, and costs are reproducible. |
| M5 — Diagnostic evaluation | Rules/classifier and labeled set | Held-out diagnostic labels, per-category metrics, and evidence records; no sibling leakage. |
| M6 — Web platform | API, job queue, database, dashboard | User can configure, queue, monitor, inspect, compare, and export an end-to-end run; partial status represented accurately. |
| M7 — Research evaluation | Baselines, ablations, uncertainty analysis | Held-out protocol, paired uncertainty estimates, multi-seed results, costs, and failure analysis documented. |

The initial build order is M1 → M2/M3 → M4 → M5 → M6 → M7. Complete the research pipeline before spending substantial effort on dashboard polish.

## 10. Recommended technology

Use Python 3.11+, PyTorch, Hugging Face Transformers/Datasets, Pandas, spaCy, Sentence-Transformers, scikit-learn (XGBoost optional), FastAPI, Pydantic, Celery, Redis, PostgreSQL, SQLAlchemy, React, TypeScript, Vite, Plotly or Recharts, MLflow, Pytest, and Docker Compose. Pin mutually compatible package versions and exact model revisions after initial compatibility checks. Treat remote/API models as optional; record prompts and deterministic/low-variance inference settings when used.

## 11. Risks and implementation rules

| Risk | Required handling |
| --- | --- |
| Transformation changes meaning accidentally | Validate independently; human-review a meaningful sample; allow uncertain/rejected. |
| Transformed gold label is wrong | Define label rules per intervention; preserve uncertainty and adjudication. |
| Diagnoses overlap | Support multi-label and unclassified outcomes. |
| Policy overfits development cases | Use unseen samples, held-out model families, and multiple seeds. |
| Query/compute cost grows | Batch, cache, use fixed budgets, and report all overhead. |
| API/model output is nondeterministic | Pin settings and repeat selected runs. |
| Dataset leakage | Split by original sample family and preserve benchmark splits. |
| Dashboard distracts from research | Validate the end-to-end pipeline first. |
| Novelty is overstated | Maintain a related-work comparison and treat novelty as unverified until reviewed. |
| Behavioral evidence is mistaken for contamination or causality | Report anomalies as indicators, not proof of training-data exposure or internal mechanism. |

## 12. Definition of success

Success means the framework runs reproducibly and produces trustworthy evidence, whether or not the hypotheses are supported. The research should separately assess:

1. **Failure discovery:** Does adaptive selection find more unique validated failures for a comparable query budget? A 15% improvement over random is a proposed target to investigate, not an assumed result.
2. **Attribution quality:** Does the framework identify failure categories on independently labeled examples?
3. **Predictive validity:** Do diagnostic scores help predict weaknesses on unseen examples?

A useful MVP is two NLI models, HANS plus one NLI development set, four controlled transformations, rule-based validation with human review, fixed/random selection and an initial adaptive policy, basic failure reports, and reproducible metrics. The broader research system adds more model configurations and tasks, six or more validated transformation families, contextual selection, held-out attribution/predictive tests, full baselines/ablations, uncertainty analysis, and the experiment dashboard.

No measured results are assumed by this implementation guide. A negative or mixed result is still informative if the experimental controls and reporting are sound.
