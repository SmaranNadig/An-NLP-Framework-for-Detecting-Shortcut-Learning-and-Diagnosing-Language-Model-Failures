# Benchmark Forensics

An NLP framework that tests whether NLI models are **right for the right reasons**. It applies
linguistically controlled interventions to benchmark items (role reversal, negation, irrelevant
distractors, entity substitution, active→passive paraphrase, and in v2 the HANS subsequence and
constituent heuristics plus hypernym/monotonicity edits), **validates** each edited item
and its new gold label, re-queries the model, and reports failures as behavioural evidence with
confidence intervals. An adaptive bandit (UCB / LinUCB) chooses which intervention to try next,
so validated failures are found with fewer model queries.

**v2** (see [docs/IMPROVEMENT_PLAN.md](docs/IMPROVEMENT_PLAN.md#v2)): twelve target models including
DeBERTa-v3, RoBERTa-large and BART-large; a three-judge validation ensemble (DeBERTa-v3-large-WANLI,
RoBERTa-large-ANLI, Qwen2.5-1.5B zero-shot); Thompson sampling and sliding-window UCB with oracle
regret; contrast consistency, calibration (ECE) and effect sizes; permutation tests, Holm correction
and leave-one-model-out checks for RQ3; occlusion and Integrated-Gradients evidence for attribution;
hypothesis-only and competency-problem artifact tests. v1 results are archived in
[reports/RESULTS_v1.md](reports/RESULTS_v1.md).

**Fix & re-test (RQ4)**: the framework also acts on its diagnosis. It fine-tunes target models on
counterfactuals its own interventions generated and validated from MNLI *training* pairs
(counterfactual augmentation), or with a product-of-experts loss against a shortcut-only model
(Clark et al., 2019), against an equal-steps MNLI control, over several seeds. It then re-runs the
diagnosis on held-out data (full HANS, MNLI dev, ANLI R1, and the study's test suites) to show
whether the shortcut went away and what it cost.

* Methodology and NLP concepts: [docs/METHODOLOGY.md](docs/METHODOLOGY.md)
* Results: [reports/RESULTS.md](reports/RESULTS.md)
* Build checklist and decisions: [docs/CHECKLIST.md](docs/CHECKLIST.md)
* Human review protocol: [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md)

## Layout

```
research/                 research engine (no web dependencies)
  nlp.py                  shared linguistic analysis (spaCy parse, overlap, SVO, negation)
  ingestion/              HANS / MNLI / ANLI / SST-2 / custom loaders, explicit label maps
  models/                 HF NLI adapter (label-map probe, cache), synthetic shortcut models
  interventions/          five controlled intervention families with label rules
  validation/             rules, fluency (GPT-2), embeddings, independent NLI judge, human review
  selection/              fixed, random, UCB1, LinUCB policies
  diagnosis/              features, rule / flip-only / logistic-regression attribution
  evaluation/             metrics, statistics, studies (RQ1-RQ3, ablations), report
  debias/                 RQ4: counterfactual data, shortcut-only model, fine-tuning, re-diagnosis study
  playground.py           single-pair analysis behind the dashboard's Playground tab
  pipeline.py             end-to-end experiment with budget accounting
backend/app/              FastAPI + SQLAlchemy (SQLite default, PostgreSQL optional) + job queue
frontend/                 React + TypeScript + Vite + Recharts dashboard
configs/                  experiment YAML, models.lock.json (pinned hub revisions)
data/                     raw / processed / annotations (git-ignored except annotations)
experiments/runs/         one folder per run: config, manifest, samples, candidates, attempts, diagnoses, metrics
reports/                  results JSON, figures, RESULTS.md
tests/                    pytest unit and integration tests
```

## Setup (Windows, PowerShell)

Python 3.11 or 3.12 (3.13+ is too new for some pinned packages).

```powershell
py -3.11 -m venv .venv
# NVIDIA GPU (recommended for v2; the code uses CUDA automatically):
.\.venv\Scripts\python -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126
# ...or CPU only (much slower with the large v2 models):
# .\.venv\Scripts\python -m pip install "torch==2.7.1+cpu" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python -m spacy download en_core_web_sm
.\.venv\Scripts\python scripts\download_models.py      # ~11 GB: v1 models + DeBERTa-v3 / RoBERTa-large / BART-large
                                                        # targets + judge ensemble -> configs/models.lock.json
.\.venv\Scripts\python -m research.cli prepare          # HANS, MNLI dev-matched, ANLI R1
```

GPU memory: loaded models are kept in least-recently-used order and released once their weights pass
`BF_GPU_BUDGET_GB` (default 4 GB, fits a 6 GB laptop GPU). Predictions are cached on disk, so this never
changes results. Set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to silence Hugging Face's symlink warning on
Windows; the download script already works around the related download race.

## Use

```powershell
# one experiment from a config
.\.venv\Scripts\python -m research.cli run configs\experiments\hans_ucb.yaml

# full research protocol (baselines, RQ1 policy comparison, ablations, RQ2, RQ3) -> reports/
.\.venv\Scripts\python -m research.cli study            # add --quick for a smaller run

# RQ4: fine-tune with counterfactuals / product of experts and re-diagnose (~1 h on a 6 GB GPU)
.\.venv\Scripts\python -m research.cli debias        # add --quick for a ~6 min smoke run

# human review CSV for a run
.\.venv\Scripts\python -m research.cli review <run_id>

# tests
.\.venv\Scripts\python -m pytest
```

Experiment configs accept `judges: ensemble` (default, v2) or `judges: legacy` (v1 single DistilRoBERTa
judge), and `policy:` one of `fixed | random | ucb | linucb | thompson | sw_ucb | exhaustive`.

Dashboard:

```powershell
cd frontend; npm install; npm run build; cd ..
.\.venv\Scripts\python -m uvicorn backend.app.main:app --port 8000
# open http://127.0.0.1:8000  (or `npm run dev` in frontend/ for hot reload on :5173)
```

API (all under `/api`): `GET datasets`, `POST datasets/import`, `GET models`, `GET interventions`,
`POST experiments`, `GET experiments`, `GET experiments/{id}`, `GET experiments/{id}/metrics`,
`GET experiments/{id}/failures`, `GET experiments/{id}/examples`, `GET experiments/{id}/report`,
`GET experiments/{id}/export/{file}`, `POST experiments/{id}/cancel`, `GET compare?ids=`,
`POST/GET annotations`, `GET studies`, `GET studies/{name}`, `GET models/catalog`, `POST playground`,
`GET playground/example?dataset=`, `POST explain` (word reliance + shortcut check for one model on one pair).

Dashboard tabs (a **Plain English** switch in the top bar shows or hides a no-jargon explanation on every panel; every column header, metric and technical word explains itself on hover or tap):

| Tab | What it is for |
|---|---|
| Overview | The problem in one example, the four research questions with their current answers, and where to go next |
| Learn | The basics for non-specialists: seven steps, a warm-up quiz, how to read every chart type, and a searchable dictionary of every term |
| Playground | Write one premise/hypothesis pair; see each model's answer and **why** (every word shaded by how much the answer relied on it, leave-one-word-out), a shortcut check, every edit with its validation, and a plain-English diagnosis of each failure |
| Experiments | Launch and inspect budgeted runs |
| Compare / Robustness | Several runs side by side; one pooled failure matrix |
| Models | Every target, judge, synthetic and fine-tuned model: what it is, what it was trained on, how it scored |
| Findings | The controlled study (RQ1-RQ3, judges, consistency, saliency, artifacts, limits) |
| Fix & re-test | RQ4: debiasing arms vs control, before/after on held-out data, re-diagnosis, training data |

## Reproducibility

Every run folder has `manifest.json` with the code version, package versions, device, dataset
provenance (source URL / hub commit, SHA-256), resolved model revisions, label maps and
label-map probe results, validator configuration, seed and full config. Model outputs are cached
by model revision + tokenizer + max length + label map + exact input, so reruns are exact and cheap.

Results: `reports/RESULTS.md` (generated tables and figures) and `reports/DISCUSSION.md`
(what the numbers say in Natural Language Processing terms). Method details: `docs/METHODOLOGY.md`. Build log and
design decisions: `docs/CHECKLIST.md`.
