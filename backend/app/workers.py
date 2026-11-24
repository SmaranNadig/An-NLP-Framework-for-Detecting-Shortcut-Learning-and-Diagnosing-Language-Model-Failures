"""Background experiment queue.

A single worker thread consumes queued experiments so HTTP requests never wait
on inference (the GPU is shared, so one job at a time is also the right
concurrency). Swap for Celery + Redis by moving `execute` into a task; the API
contract does not change. Cancellation is cooperative (checked between samples),
and partial results are persisted with an accurate status."""
from __future__ import annotations

import json
import queue
import threading
import traceback
from datetime import datetime, timezone

from research.pipeline import ExperimentConfig, run_experiment
from research.utils import RUNS, file_sha256, read_jsonl

from .database import (Artifact, Diagnosis, Experiment, InterventionAttempt, Metric, PredictionRow,
                       SessionLocal, Transformation, ValidationRecord)

_q: "queue.Queue[str]" = queue.Queue()
_cancel: dict[str, threading.Event] = {}
_thread: threading.Thread | None = None


def submit(exp_id: str) -> None:
    _cancel[exp_id] = threading.Event()
    _q.put(exp_id)
    _ensure_thread()


def cancel(exp_id: str) -> bool:
    ev = _cancel.get(exp_id)
    if ev:
        ev.set()
        return True
    return False


def _ensure_thread():
    global _thread
    if _thread is None or not _thread.is_alive():
        _thread = threading.Thread(target=_loop, daemon=True, name="experiment-worker")
        _thread.start()


def _loop():
    while True:
        exp_id = _q.get()
        try:
            execute(exp_id)
        except Exception:
            traceback.print_exc()


def _set(exp_id: str, **fields):
    with SessionLocal() as db:
        e = db.get(Experiment, exp_id)
        for k, v in fields.items():
            setattr(e, k, v)
        db.commit()


def execute(exp_id: str) -> None:
    with SessionLocal() as db:
        e = db.get(Experiment, exp_id)
        if e.status == "cancelled":
            return
        cfg = ExperimentConfig(**e.config)
    _set(exp_id, status="running")
    ev = _cancel.setdefault(exp_id, threading.Event())

    def progress(st: dict):
        _set(exp_id, progress={k: v for k, v in st.items() if k not in {"run_id"}})

    try:
        out = run_experiment(cfg, run_id=exp_id, progress=progress, cancel=ev)
        status = json.loads((out / "status.json").read_text())
        ingest(exp_id)
        _set(exp_id, status=status["status"], error=status.get("error"),
             finished=datetime.now(timezone.utc))
    except Exception as ex:
        _set(exp_id, status="failed", error=repr(ex), finished=datetime.now(timezone.utc))


def register_existing_runs() -> list[str]:
    """Make runs created from the CLI (`research.cli run`) visible in the dashboard."""
    added = []
    if not RUNS.exists():
        return added
    with SessionLocal() as db:
        known = {e for (e,) in db.query(Experiment.id).all()}
    for d in sorted(RUNS.iterdir()):
        st, cfg = d / "status.json", d / "config.json"
        if d.name in known or not (st.exists() and cfg.exists() and (d / "metrics.json").exists()):
            continue
        status = json.loads(st.read_text())
        config = json.loads(cfg.read_text())
        with SessionLocal() as db:
            db.add(Experiment(id=d.name, name=config.get("name", d.name), status=status.get("status", "completed"),
                              config=config, progress={k: v for k, v in status.items() if k != "run_id"},
                              error=status.get("error")))
            db.commit()
        ingest(d.name)
        added.append(d.name)
    return added


def ingest(exp_id: str) -> None:
    """Load a run directory's artifacts into the relational store."""
    out = RUNS / exp_id
    with SessionLocal() as db:
        for c in read_jsonl(out / "candidates.jsonl"):
            if not c.get("candidate_id"):
                continue
            db.merge(Transformation(candidate_id=c["candidate_id"], experiment_id=exp_id,
                                    parent_sample_id=c["parent_sample_id"], intervention=c["intervention"],
                                    variant=c["variant"], test_type=c["test_type"], premise=c["premise"],
                                    hypothesis=c["hypothesis"], expected_label=c["expected_label"],
                                    label_rule=c["label_rule"], edit=c["edit"]))
            v = c.get("validation")
            if v:
                db.add(ValidationRecord(experiment_id=exp_id, candidate_id=c["candidate_id"], state=v["state"],
                                        method=v["method"], confidence=v["confidence"], checks=v["checks"],
                                        reasons=v["reasons"]))
        for a in read_jsonl(out / "attempts.jsonl"):
            db.merge(InterventionAttempt(
                attempt_id=a["attempt_id"], experiment_id=exp_id, model=a["model"], policy=a["policy"],
                step=a["step"], sample_id=a["sample_id"], intervention=a["intervention"],
                candidate_id=a.get("candidate_id"), selection_prob=a["selection_prob"], context=a["context"],
                validation_state=a.get("validation_state"), target_queried=a["target_queried"],
                failure=a.get("failure"), unique_failure=a.get("unique_failure"), reward=a["reward"],
                target_queries=a["target_queries"], record=a))
            if a.get("target_queried"):
                db.add(PredictionRow(experiment_id=exp_id, model=a["model"], sample_id=a["sample_id"],
                                     candidate_id=a["candidate_id"], label=a["pred_native"],
                                     probs=a["pred_probs"], latency_ms=a.get("latency_ms")))
        bl = json.loads((out / "baseline.json").read_text())
        for m, preds in bl.items():
            for sid, p in preds.items():
                db.add(PredictionRow(experiment_id=exp_id, model=m, sample_id=sid, candidate_id=None,
                                     label=p["label"], probs=p["probs"], latency_ms=p["latency_ms"]))
        db.flush()
        for d in read_jsonl(out / "diagnoses.jsonl"):
            db.merge(Diagnosis(attempt_id=d["attempt_id"], experiment_id=exp_id, model=d["model"],
                               categories=d["categories"], evidence=d["evidence"],
                               verification=d["verification"], features=d["features"]))
        db.merge(Metric(experiment_id=exp_id, payload=json.loads((out / "metrics.json").read_text())))
        for f in sorted(out.iterdir()):
            db.add(Artifact(experiment_id=exp_id, kind=f.suffix.lstrip("."), path=str(f), sha256=file_sha256(f)))
        e = db.get(Experiment, exp_id)
        e.manifest = json.loads((out / "manifest.json").read_text())
        db.commit()
