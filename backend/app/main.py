"""FastAPI orchestration layer.  Run:  uvicorn backend.app.main:app --port 8000"""
from __future__ import annotations

import csv
import io
import json
import tempfile
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from research.ingestion import DATASETS
from research.ingestion.loaders import PROCESSED, import_custom
from research.interventions import INTERVENTIONS
from research.models import MODELS
from research.pipeline import ExperimentConfig
from research.utils import REPORTS, RUNS, stable_hash

from . import workers
from .database import (Annotation, Diagnosis, Experiment, InterventionAttempt, Metric, SessionLocal,
                       ValidationRecord, init_db)

@asynccontextmanager
async def lifespan(_app):
    init_db()
    with SessionLocal() as db:   # jobs interrupted by a restart are not silently "running"
        for e in db.scalars(select(Experiment).where(Experiment.status.in_(["running", "queued"]))):
            e.status, e.error = "failed", "server restarted before completion (partial results kept)"
        db.commit()
    workers.register_existing_runs()
    yield


app = FastAPI(title="Benchmark Forensics API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])
MAX_UPLOAD = 20 * 1024 * 1024


# ------------------------------------------------------------------ schemas

class ExperimentIn(BaseModel):
    name: str = Field(default="experiment", max_length=100)
    dataset: str = "hans"
    models: list[str] = ["bert-small-mnli"]
    interventions: list[str] = list(INTERVENTIONS)
    policy: str = "ucb"
    n_samples: int | None = Field(default=200, ge=1, le=10000)
    budget: int | None = Field(default=200, ge=1, le=100000)
    per_sample_budget: int = Field(default=2, ge=1, le=10)
    seed: int = 0
    validation: str = "full"
    lambda_cost: float = 0.0
    mu_redundancy: float = 0.5
    ucb_c: float = 0.5
    linucb_alpha: float = 0.5
    failure_def: str = "incorrect"
    judges: str = "ensemble"
    sw_window: int = Field(default=200, ge=10, le=100000)


class AnnotationIn(BaseModel):
    candidate_id: str
    experiment_id: str | None = None
    annotator: str = Field(min_length=1, max_length=64)
    valid: bool
    label: str | None = None
    category: str | None = None
    notes: str | None = Field(default=None, max_length=2000)


def _exp(db, exp_id: str) -> Experiment:
    e = db.get(Experiment, exp_id)
    if e is None:
        raise HTTPException(404, "experiment not found")
    return e


def _summary(e: Experiment) -> dict:
    return {"id": e.id, "name": e.name, "status": e.status, "config": e.config, "progress": e.progress,
            "error": e.error, "created": e.created, "finished": e.finished}


# ------------------------------------------------------------------ catalogue

@app.get("/api/datasets")
def list_datasets():
    out = []
    for name, spec in DATASETS.items():
        mf = PROCESSED / f"{name}.manifest.json"
        m = json.loads(mf.read_text()) if mf.exists() else {}
        out.append({"name": name, "task": spec["task"], "role": spec["role"], "prepared": mf.exists(),
                    "n": m.get("n"), "version": m.get("fingerprint") or m.get("raw_sha256", "")[:12]})
    for mf in PROCESSED.glob("*.manifest.json"):
        m = json.loads(mf.read_text())
        if m["name"] not in DATASETS:
            out.append({"name": m["name"], "task": m["task"], "role": "custom", "prepared": True, "n": m["n"]})
    return out


@app.post("/api/datasets/import")
async def import_dataset(file: UploadFile = File(...), name: str = Form(...), task: str = Form("nli")):
    if task not in {"nli", "sentiment"}:
        raise HTTPException(400, "task must be nli or sentiment")
    if not name.isidentifier() or name in DATASETS:
        raise HTTPException(400, "name must be a new identifier")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".jsonl", ".csv"}:
        raise HTTPException(400, "upload .jsonl or .csv")
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large (20 MB max)")
    with tempfile.TemporaryDirectory() as d:   # the upload itself is not retained
        p = Path(d) / f"upload{suffix}"
        p.write_bytes(data)
        try:
            out = import_custom(str(p), task, name)
        except (ValueError, KeyError) as e:
            raise HTTPException(422, f"invalid dataset: {e}")
    return {"name": name, "path": str(out)}


@app.get("/api/models")
def list_models(task: str | None = None):
    from research.models.registry import refresh_finetuned

    refresh_finetuned()   # pick up checkpoints trained since the server started
    return [{"name": k, **v} for k, v in MODELS.items() if v.get("role") != "validator"
            and (task is None or v["task"] == task)]


TRAINING_DATA = {  # what each checkpoint saw in training, for the model catalogue
    "prajjwal1": "MNLI", "typeform": "MNLI", "cross-encoder/nli-deberta": "SNLI + MNLI",
    "MoritzLaurer/DeBERTa-v3-base-mnli": "MNLI", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli": "MNLI + FEVER + ANLI",
    "MoritzLaurer/DeBERTa-v3-large": "MNLI + FEVER + ANLI + LingNLI + WANLI", "FacebookAI/roberta-large-mnli": "MNLI",
    "facebook/bart-large-mnli": "MNLI", "ynie/roberta-large": "SNLI + MNLI + FEVER + ANLI R1-R3",
    "Qwen/": "none for NLI (instruction-tuned LLM, used zero-shot)", "cross-encoder/nli-distilroberta": "SNLI + MNLI",
}


def _training_data(spec: dict) -> str:
    if spec.get("finetuned"):
        f = spec["finetuned"]
        return f"base model, then {f['n_examples']:,} examples: {f['arm_label']}"
    if spec.get("kind") == "synthetic":
        return "none (hand-written rule)"
    hub = spec.get("hub_id", "")
    hits = [k for k in TRAINING_DATA if hub.startswith(k)]   # longest prefix wins (base-mnli vs base-mnli-fever-anli)
    return TRAINING_DATA[max(hits, key=len)] if hits else "see model card"


@app.get("/api/models/catalog")
def model_catalog():
    """Every model (targets, judges, synthetic, fine-tuned) with role, training data and the
    study's headline results for it, so the dashboard can explain what each one is."""
    from research.models.registry import refresh_finetuned

    refresh_finetuned()
    res = REPORTS / "results"
    load = lambda n: json.loads((res / f"{n}.json").read_text()) if (res / f"{n}.json").exists() else {}
    base, judges_h, judges_m, debias = load("baseline_accuracy"), load("judges_hans"), load("judges_mnli"), load("debias")
    weights = judges_h.get("weights", {})
    ft_results = {n: m for b in debias.get("bases", {}).values() for n, m in b.get("models", {}).items()}
    out = []
    for name, spec in MODELS.items():
        row = {"name": name, "role": "fine-tuned" if spec.get("finetuned") else spec.get("role"),
               "family": spec.get("family"), "params": spec.get("params"), "hub_id": spec.get("hub_id"),
               "kind": spec.get("kind"), "training_data": _training_data(spec), "shortcut": spec.get("shortcut"),
               "finetuned": spec.get("finetuned"), "results": {}}
        if name in ft_results:
            b = ft_results[name]["benchmarks"]
            row["results"] = {"hans": b["hans"]["accuracy"], "mnli": b["mnli"]["accuracy"],
                              "anli_r1": b["anli_r1"]["accuracy"], "hans_full": True,
                              **{f"hans_{h}": b["hans"].get(f"{h}/non_entailment")
                                 for h in ("lexical_overlap", "subsequence", "constituent")}}
        elif any(name in base.get(d, {}) for d in base):
            row["results"] = {d: base[d][name]["accuracy"] for d in base if name in base[d]}
            row["results"].update({f"hans_{h}": base.get("hans", {}).get(name, {}).get(f"{h}/non_entailment")
                                   for h in ("lexical_overlap", "subsequence", "constituent")})
        if name in weights:
            row["judge"] = {"weight_binary": weights[name]["nli2"], "weight_3class": weights[name]["nli3"],
                            "hans_accuracy": judges_h.get("judges", {}).get(name, {}).get("original_accuracy"),
                            "mnli_accuracy": judges_m.get("judges", {}).get(name, {}).get("original_accuracy"),
                            "hans_rule_agreement": judges_h.get("judges", {}).get(name, {}).get("agrees_with_rule_label")}
        out.append(row)
    return out


class PlaygroundIn(BaseModel):
    premise: str = Field(min_length=1, max_length=1000)
    hypothesis: str = Field(min_length=1, max_length=1000)
    gold: str = "entailment"
    models: list[str] = Field(default_factory=lambda: ["bert-small-mnli"], min_length=1, max_length=3)
    validation: str = "full"


@app.post("/api/playground")
def playground(body: PlaygroundIn):
    from research.playground import analyze

    try:
        return analyze(body.premise, body.hypothesis, body.gold, body.models, body.validation)
    except ValueError as e:
        raise HTTPException(422, str(e))


class ExplainIn(BaseModel):
    premise: str = Field(min_length=1, max_length=1000)
    hypothesis: str = Field(min_length=1, max_length=1000)
    model: str
    label: str | None = None   # explain this native label instead of the model's own answer


@app.post("/api/explain")
def explain(body: ExplainIn):
    """Word reliance (leave-one-word-out) for one model on one pair, plus the shortcut check:
    the dashboard's on-demand "why did it answer that?" for any test case."""
    from research.explain import explain_prediction, shortcut_check
    from research.models.registry import MODELS, get_model
    from research.playground import _LOCK

    if body.model not in MODELS:
        raise HTTPException(404, f"unknown model {body.model}")
    with _LOCK:
        m = get_model(body.model)
        pred = m.predict_one((body.premise, body.hypothesis))
        exp = explain_prediction(m, body.premise, body.hypothesis, body.label or pred.label)
    return {"label": pred.label, "probs": pred.probs, "explanation": exp,
            "shortcut_check": shortcut_check(body.premise, body.hypothesis)}


@app.get("/api/playground/example")
def playground_example(dataset: str = "hans", seed: int | None = None):
    from research.playground import random_example

    if dataset not in ("hans", "mnli", "anli_r1"):
        raise HTTPException(422, "dataset must be hans, mnli or anli_r1")
    return random_example(dataset, seed)


@app.get("/api/interventions")
def list_interventions():
    return [{"name": i.name, "test_type": i.test_type, "description": i.description}
            for i in INTERVENTIONS.values()]


# ------------------------------------------------------------------ experiments

@app.post("/api/experiments", status_code=201)
def create_experiment(body: ExperimentIn):
    cfg = ExperimentConfig(**body.model_dump())
    try:
        cfg.validate()
    except ValueError as e:
        raise HTTPException(422, str(e))
    exp_id = f"{datetime.now():%Y%m%d-%H%M%S}-{stable_hash(body.model_dump_json(), n=6)}"
    with SessionLocal() as db:
        db.add(Experiment(id=exp_id, name=cfg.name, status="queued", config=asdict(cfg), progress={}))
        db.commit()
    workers.submit(exp_id)
    return {"id": exp_id, "status": "queued"}


@app.get("/api/experiments")
def list_experiments():
    # Pick up runs finished from the CLI while the server was already running.
    workers.register_existing_runs()
    with SessionLocal() as db:
        return [_summary(e) for e in db.scalars(select(Experiment).order_by(Experiment.created.desc()))]


@app.get("/api/experiments/{exp_id}")
def get_experiment(exp_id: str):
    with SessionLocal() as db:
        e = _exp(db, exp_id)
        return {**_summary(e), "manifest": e.manifest}


@app.post("/api/experiments/{exp_id}/cancel")
def cancel_experiment(exp_id: str):
    with SessionLocal() as db:
        e = _exp(db, exp_id)
        if e.status in {"completed", "failed", "cancelled"}:
            raise HTTPException(409, f"experiment already {e.status}")
        if e.status == "queued":
            e.status = "cancelled"
            db.commit()
    workers.cancel(exp_id)
    return {"id": exp_id, "cancel_requested": True}


@app.get("/api/experiments/{exp_id}/metrics")
def get_metrics(exp_id: str):
    with SessionLocal() as db:
        _exp(db, exp_id)
        m = db.get(Metric, exp_id)
        if m is None:
            raise HTTPException(404, "metrics not available yet")
        return m.payload


@app.get("/api/experiments/{exp_id}/failures")
def get_failures(exp_id: str, model: str | None = None, category: str | None = None,
                 limit: int = Query(200, le=2000), offset: int = 0):
    with SessionLocal() as db:
        _exp(db, exp_id)
        q = select(Diagnosis, InterventionAttempt).join(
            InterventionAttempt, InterventionAttempt.attempt_id == Diagnosis.attempt_id).where(
            Diagnosis.experiment_id == exp_id)
        if model:
            q = q.where(Diagnosis.model == model)
        rows = db.execute(q).all()
        out = []
        for d, a in rows:
            if category and category not in d.categories:
                continue
            r = a.record
            out.append({"attempt_id": d.attempt_id, "model": d.model, "categories": d.categories,
                        "evidence": d.evidence, "verification": d.verification, "intervention": a.intervention,
                        "sample_id": a.sample_id, "premise": r.get("premise"), "hypothesis": r.get("hypothesis"),
                        "orig_premise": r.get("orig_premise"), "orig_hypothesis": r.get("orig_hypothesis"),
                        "expected_label": r.get("expected_label"), "pred_label": r.get("pred_label"),
                        "orig_pred_label": r.get("orig_pred_label"), "features": d.features})
        return {"total": len(out), "items": out[offset:offset + limit]}


@app.get("/api/experiments/{exp_id}/examples")
def get_examples(exp_id: str, model: str | None = None, intervention: str | None = None,
                 only_failures: bool = False, state: str | None = None,
                 limit: int = Query(100, le=2000), offset: int = 0):
    with SessionLocal() as db:
        _exp(db, exp_id)
        q = select(InterventionAttempt).where(InterventionAttempt.experiment_id == exp_id)
        if model:
            q = q.where(InterventionAttempt.model == model)
        if intervention:
            q = q.where(InterventionAttempt.intervention == intervention)
        if only_failures:
            q = q.where(InterventionAttempt.failure.is_(True))
        if state:
            q = q.where(InterventionAttempt.validation_state == state)
        total = db.scalar(select(func.count()).select_from(q.subquery()))
        rows = db.scalars(q.order_by(InterventionAttempt.model, InterventionAttempt.step).offset(offset).limit(limit))
        diag = {d.attempt_id: d for d in db.scalars(select(Diagnosis).where(Diagnosis.experiment_id == exp_id))}
        vals = {v.candidate_id: v for v in db.scalars(select(ValidationRecord).where(
            ValidationRecord.experiment_id == exp_id))}
        items = []
        for a in rows:
            r = dict(a.record)
            r.pop("context", None)
            v = vals.get(a.candidate_id)
            r["validation"] = {"state": v.state, "checks": v.checks, "reasons": v.reasons,
                               "confidence": v.confidence} if v else None
            d = diag.get(a.attempt_id)
            r["diagnosis"] = {"categories": d.categories, "evidence": d.evidence,
                              "verification": d.verification} if d else None
            items.append(r)
        return {"total": total, "items": items}


@app.get("/api/experiments/{exp_id}/report")
def get_report(exp_id: str):
    with SessionLocal() as db:
        e = _exp(db, exp_id)
        files = sorted(p.name for p in (RUNS / exp_id).glob("*")) if (RUNS / exp_id).exists() else []
        return {"id": exp_id, "status": e.status, "manifest": e.manifest, "files": files,
                "exports": {"metrics_json": f"/api/experiments/{exp_id}/export/metrics.json",
                            "examples_csv": f"/api/experiments/{exp_id}/export/examples.csv",
                            "attempts_jsonl": f"/api/experiments/{exp_id}/export/attempts.jsonl",
                            "candidates_jsonl": f"/api/experiments/{exp_id}/export/candidates.jsonl",
                            "diagnoses_jsonl": f"/api/experiments/{exp_id}/export/diagnoses.jsonl",
                            "manifest_json": f"/api/experiments/{exp_id}/export/manifest.json",
                            "config_json": f"/api/experiments/{exp_id}/export/config.json"}}


EXPORTABLE = {"metrics.json", "attempts.jsonl", "candidates.jsonl", "diagnoses.jsonl", "manifest.json",
              "config.json", "samples.jsonl", "baseline.json"}


@app.get("/api/experiments/{exp_id}/export/{fname}")
def export(exp_id: str, fname: str):
    with SessionLocal() as db:
        _exp(db, exp_id)
    if fname == "examples.csv":
        cols = ["model", "sample_id", "intervention", "variant", "test_type", "validation_state",
                "orig_premise", "orig_hypothesis", "premise", "hypothesis", "gold_label", "expected_label",
                "orig_pred_label", "pred_label", "failure", "induced_failure", "unique_failure", "label_rule"]
        from research.utils import read_jsonl

        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for a in read_jsonl(RUNS / exp_id / "attempts.jsonl"):
            if a.get("target_queried"):
                w.writerow(a)
        buf.seek(0)
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                                 headers={"Content-Disposition": f"attachment; filename={exp_id}-examples.csv"})
    if fname not in EXPORTABLE or not (RUNS / exp_id / fname).exists():
        raise HTTPException(404, "export not found")
    return FileResponse(RUNS / exp_id / fname, filename=f"{exp_id}-{fname}")


# ------------------------------------------------------------------ comparison + review

@app.get("/api/compare")
def compare(ids: str):
    out = {}
    with SessionLocal() as db:
        for i in ids.split(","):
            m = db.get(Metric, i)
            e = db.get(Experiment, i)
            if m and e:
                out[i] = {"name": e.name, "config": e.config,
                          "models": {k: {kk: v[kk] for kk in ("original_accuracy", "transformed_accuracy",
                                                              "failure_discovery_efficiency", "by_intervention",
                                                              "unique_validated_failures", "target_queries",
                                                              "discovery_curve")}
                                     for k, v in m.payload["models"].items()},
                          "diagnoses": m.payload.get("diagnoses", {})}
    return out


@app.post("/api/annotations", status_code=201)
def add_annotation(body: AnnotationIn):
    with SessionLocal() as db:
        a = Annotation(**body.model_dump())
        db.add(a)
        db.commit()
        return {"id": a.id}


@app.get("/api/annotations")
def list_annotations(experiment_id: str | None = None):
    with SessionLocal() as db:
        q = select(Annotation)
        if experiment_id:
            q = q.where(Annotation.experiment_id == experiment_id)
        anns = list(db.scalars(q))
        states = {v.candidate_id: v.state for v in db.scalars(select(ValidationRecord))}
        from research.evaluation.stats import wilson

        quality = {}
        for st in ("accepted", "uncertain", "rejected"):
            rs = [a for a in anns if states.get(a.candidate_id) == st]
            k = sum(a.valid for a in rs)
            quality[st] = {"n": len(rs), "valid": k, "ci95": wilson(k, len(rs))}
        return {"items": [{c.name: getattr(a, c.name) for c in Annotation.__table__.columns} for a in anns],
                "quality": quality}


def robustness_matrix(runs_dir: Path, validation: str = "full", failure_def: str = "checklist") -> dict:
    """Pool every completed run's per-intervention failure counts by (dataset, model, intervention).

    Only runs with the same validation mode and failure definition are pooled, since "failure"
    means different things across those settings.
    """
    from research.evaluation.stats import wilson

    cells: dict = {}
    acc: dict = {}
    used: dict = {}
    if not runs_dir.exists():
        return {"validation": validation, "failure_def": failure_def, "datasets": {}}
    for d in sorted(runs_dir.iterdir()):
        st, cfg, met = d / "status.json", d / "config.json", d / "metrics.json"
        if not (st.exists() and cfg.exists() and met.exists()):
            continue
        if json.loads(st.read_text()).get("status") != "completed":
            continue
        c = json.loads(cfg.read_text())
        if c.get("validation", "full") != validation or c.get("failure_def", "checklist") != failure_def:
            continue
        ds = c.get("dataset")
        used.setdefault(ds, []).append({"id": d.name, "name": c.get("name", d.name), "policy": c.get("policy")})
        for model, mm in json.loads(met.read_text()).get("models", {}).items():
            a = acc.setdefault(ds, {}).setdefault(model, {"ok": 0, "n": 0, "tok": 0, "tn": 0})
            for key, kk, nn in (("original_accuracy", "ok", "n"), ("transformed_accuracy", "tok", "tn")):
                r = mm.get(key) or {}
                a[kk] += r.get("k") or 0
                a[nn] += r.get("n") or 0
            for iv, v in (mm.get("by_intervention") or {}).items():
                f = v.get("failure") or {}
                cell = cells.setdefault(ds, {}).setdefault(model, {}).setdefault(iv, {"k": 0, "n": 0, "runs": 0})
                cell["k"] += f.get("k") or 0
                cell["n"] += f.get("n") or 0
                cell["runs"] += 1
    out = {}
    for ds, models in cells.items():
        rows = {}
        for model, ivs in models.items():
            a = acc[ds][model]
            rows[model] = {
                "interventions": {iv: {**c, "rate": c["k"] / c["n"] if c["n"] else None, "ci95": list(wilson(c["k"], c["n"]))}
                                  for iv, c in ivs.items()},
                "original_accuracy": a["ok"] / a["n"] if a["n"] else None,
                "transformed_accuracy": a["tok"] / a["tn"] if a["tn"] else None,
            }
        out[ds] = {"runs": used[ds], "models": rows}
    return {"validation": validation, "failure_def": failure_def, "datasets": out}


@app.get("/api/robustness")
def robustness(validation: str = "full", failure_def: str = "checklist"):
    workers.register_existing_runs()
    return robustness_matrix(RUNS, validation, failure_def)


@app.get("/api/studies")
def studies():
    d = REPORTS / "results"
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))} if d.exists() else {}


@app.get("/api/studies/{name}")
def study(name: str):
    """One study result file (lighter than /api/studies for pages that need a single one)."""
    f = REPORTS / "results" / f"{name}.json"
    if not name.replace("_", "").isalnum() or not f.exists():
        raise HTTPException(404, "no such study result")
    return json.loads(f.read_text())


# Serve the built dashboard if present (npm run build in frontend/), with a
# single-page-app fallback so deep links like /experiments/<id> load.
_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _dist.exists():
    app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def dashboard(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "not found")
        f = (_dist / path).resolve()
        if path and f.is_file() and _dist.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(_dist / "index.html")
