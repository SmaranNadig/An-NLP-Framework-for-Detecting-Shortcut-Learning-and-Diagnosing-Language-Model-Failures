# Benchmark Forensics — Build Checklist

Tracks `implementation.md` milestones M1–M7. `[x]` done and tested, `[~]` tooling done but needs a person, `[ ]` not done.

## Decisions taken (and why)

| Decision | Reason |
|---|---|
| Project root = `nlpel/` with `research/`, `backend/`, `frontend/` | Matches the suggested layout without an extra nesting level |
| SQLite by default; PostgreSQL optional via `DATABASE_URL` | Guide allows a simpler MVP setup; zero-setup demo |
| In-process job queue (one worker thread) instead of Celery + Redis | Report: "lightweight queue acceptable for MVP"; same API contract |
| Run manifests (JSON) instead of MLflow | Same reproducibility information, no extra server |
| CPU-only PyTorch; small model ladder (prajjwal1 BERT tiny/mini/small/medium-MNLI + DistilBERT-MNLI) | No GPU and a slow link; a 5-model capacity ladder gives RQ3 more points than 2 large models |
| Validator = `cross-encoder/nli-distilroberta-base` (different architecture and training data from every target) | Independent judge that fits on CPU; never used as a target |
| prajjwal1 label order `[contradiction, entailment, neutral]` fixed in the registry | Config `id2label` is generic; resolved empirically on 500 held-aside MNLI pairs (0.61–0.74 acc vs ≤0.41 for any other order). Label map is part of the cache key |
| HANS pinned to a resolved GitHub commit; MNLI/ANLI/SST-2 pinned parquet revisions | Exact reproducibility; no unpinned `load_dataset` |
| Judge runs **edit-level** checks only (H vs H′), not a veto on (P′, H′) | The judge shares the lexical-overlap heuristic: it agreed with the role-reversal label rule on only 18/161 HANS pairs, so a veto would delete exactly the tests that expose the shortcut. Veto kept as `strict` ablation |
| Per-family semantic checks (embedding cosine only where meaning must be preserved) | Sentence embeddings are insensitive to negation and argument order, so cosine cannot validate those edits |
| Animacy + selectional-restriction constraint on role reversal; passivization declines under negation/quantifiers | Swaps like "a balloon is flying this fellow" are ungrammatical-in-meaning; voice change can move quantifier scope |
| Default failure definition = CheckList (INV: prediction changed; DIR/MFT: wrong) | Counting pre-existing errors as invariance failures inflated HANS numbers; `incorrect` and `induced` kept as options |
| Synthetic-model ground truth is per failure (the branch that fired) | A fallback branch (overlap inside the length model) is not the planted shortcut; labelling by model name was wrong |
| Human review = tooling + CSV export only | Human labels must come from a person; nothing is marked human-reviewed automatically |

## M1 — Baseline evaluator
- [x] Canonical `Sample` record, explicit label spaces (`research/schemas.py`)
- [x] Explicit 3-class → binary mapping for HANS (`research/ingestion/labels.py`)
- [x] Loaders: HANS (commit-pinned), MNLI dev-matched, ANLI R1, SST-2, custom JSONL/CSV + manifests with hashes
- [x] HF NLI adapter: label-map probe, registry override, resolved revision recorded
- [x] Persistent prediction cache keyed by model revision + tokenizer + max_len + label map + input
- [x] Synthetic shortcut models with per-input mechanism
- [x] Baseline run: 5 models × 3 datasets (`reports/RESULTS.md` §1)

## M2 — Intervention engine (5 controlled transformations)
- [x] Role reversal (nsubj↔dobj swap, hypothesis + premise-MFT variants, animacy constraint)
- [x] Negation (do-support / aux + not, scope checks)
- [x] Irrelevant distractor (unrelated sentence / Naik tautology)
- [x] Entity substitution (PERSON NER or occupation noun, consistent across P and H)
- [x] Passivization (active → passive with lemminflect participles)
- [x] Unit tests on hand-written sentences for every family (`tests/test_interventions.py`)

## M3 — Validation
- [x] Rule checks: changed, well-formed, intended edit present (re-parse), label-rule preconditions
- [x] Fluency check (DistilGPT-2 NLL delta)
- [x] Semantic screening (MiniLM cosine) — per family
- [x] Independent NLI judge: H vs H′ contradiction for negation, mutual entailment for passives
- [x] States accepted / rejected / uncertain; modes full / strict / rules_only / none
- [~] Human review export/import + acceptance precision with Wilson CI (tooling + dashboard done; needs annotators)

## M4 — Adaptive selector
- [x] Fixed, random, UCB1, contextual LinUCB with selection probabilities
- [x] Reward = new validated failure − λ·query cost − μ·redundancy; invalid → 0
- [x] Budget accounting: target queries, validator queries, generation attempts, wall-clock
- [x] Equal-budget, multi-seed policy comparison + discovery curves + diversity metrics

## M5 — Diagnosis
- [x] Feature extraction (overlap, syntactic displacement, negation delta, bigram overlap, confidence change, cross-model agreement)
- [x] Rule-based multi-label attribution with evidence + verification status (`behavioral_evidence_only`)
- [x] Flip-only baseline and logistic-regression attribution
- [x] Evaluation on synthetic ground truth (macro-F1, GroupKFold by parent sample, feature ablations)
- [x] Predictive validity: susceptibility vs held-out HANS / ANLI error (Spearman + bootstrap CI, accuracy-only baseline)

## M6 — Web platform
- [x] SQLAlchemy schema (datasets, samples, models, experiments, attempts, validations, predictions, diagnoses, annotations, metrics, artifacts)
- [x] FastAPI endpoints + job queue + cancellation + partial status + CLI-run import (`tests/test_api.py`)
- [x] React dashboard: setup, progress, overview, forensic explorer, comparison, studies, review, export

## M7 — Research evaluation
- [x] Baselines: standard eval, fixed, random, CheckList-style exhaustive, UCB (non-contextual), rule diagnosis
- [x] Ablations: no validation, rules-only, strict judge, no redundancy penalty, query-cost penalty, no context (UCB vs LinUCB), no structural / confidence / intervention-type features
- [x] Paired bootstrap CIs, McNemar, multi-seed results, cost tables
- [x] Results report (`reports/RESULTS.md`), methodology (`docs/METHODOLOGY.md`), reproducibility README

## Known limitations (reported, not hidden)
- Role reversal is barely applicable to MNLI (5 valid tests from 1000 pairs), so its RQ3 score is illustrative only.
- Human review tooling is built, but no human labels have been collected; validation precision is not yet measured.
- RQ3 has 9 models; correlations are exploratory with wide CIs.
- Small CPU models only; findings about large models are not claimed.
