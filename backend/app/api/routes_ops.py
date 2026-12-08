"""Classifier, security, regression, dashboard and settings endpoints."""
import json

from fastapi import APIRouter, Depends, HTTPException

from app.api.schemas import Label, PredictRequest, RegressionCaseIn, RegressionRunRequest, SettingsUpdate
from app.core.config import PROJECT_ROOT
from app.rag.pipeline import ollama_status
from app.security.suite import load_cases, run_suite
from app.services import Services, get_services

router = APIRouter()
SECURITY_CASES = PROJECT_ROOT / "data" / "security" / "security_cases.json"
REGRESSION_SAMPLES = PROJECT_ROOT / "data" / "eval" / "regression_cases.json"


# ---- classifier --------------------------------------------------------------
@router.get("/api/classifier", tags=["Classifier"], summary="Model info, metrics report and coefficients")
def classifier_info(s: Services = Depends(get_services)):
    report_path = s.settings.models_dir / "classifier_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else None
    attribution_path = PROJECT_ROOT / "data" / "eval" / "generated" / "attribution_report.json"
    attribution = json.loads(attribution_path.read_text()) if attribution_path.exists() else None
    return {"info": s.classifier.info(), "report": report, "attribution_report": attribution}


@router.post("/api/classifier/predict", tags=["Classifier"], summary="Classify a feature vector")
def classifier_predict(req: PredictRequest, s: Services = Depends(get_services)):
    from app.evaluation.metrics import WEIGHTS

    f = req.model_dump()
    overall = sum(WEIGHTS[k] * f[k] for k in WEIGHTS)
    return {**s.classifier.predict(f, overall), "overall_score": round(overall, 4)}


@router.post("/api/classifier/reload", tags=["Classifier"], summary="Reload the model file from disk")
def classifier_reload(s: Services = Depends(get_services)):
    s.classifier.load()
    return s.classifier.info()


# ---- security ----------------------------------------------------------------
@router.get("/api/security/cases", tags=["Security"], summary="List prompt-injection test cases")
def security_cases():
    return load_cases(SECURITY_CASES)


@router.post("/api/security/run", tags=["Security"], summary="Run the security suite in isolated knowledge bases")
def security_run(s: Services = Depends(get_services)):
    suite = run_suite(load_cases(SECURITY_CASES), s.pipeline, s.embedder, s.cfg())
    for r, c in zip(suite["results"], load_cases(SECURITY_CASES)):
        r["known_limitation"] = c.get("known_limitation", False)
    run_id = s.security_repo.save(suite)
    return {"id": run_id, **suite}


@router.get("/api/security/latest", tags=["Security"])
def security_latest(s: Services = Depends(get_services)):
    return {"latest": s.security_repo.latest(), "history": s.security_repo.history()}


# ---- regression --------------------------------------------------------------
@router.get("/api/regression/cases", tags=["Regression"])
def regression_cases(s: Services = Depends(get_services)):
    return s.regression_repo.list_cases()


@router.post("/api/regression/cases", tags=["Regression"], status_code=201)
def create_regression_case(req: RegressionCaseIn, s: Services = Depends(get_services)):
    return s.regression_repo.create_case(req.name, req.question, req.expected_answer, req.expected_sources)


@router.post("/api/regression/cases/from-evaluation/{eval_id}", tags=["Regression"], status_code=201,
             summary="Save an evaluated playground answer as a regression test case")
def case_from_evaluation(eval_id: int, s: Services = Depends(get_services)):
    ev = s.evals.get(eval_id)
    if not ev:
        raise HTTPException(404, "Evaluation not found")
    sources = sorted({r["filename"] for r in ev["retrieved"] if r.get("used_in_answer")})
    return s.regression_repo.create_case(ev["question"][:80], ev["question"], ev["answer"], sources)


@router.post("/api/regression/cases/load-samples", tags=["Regression"])
def load_regression_samples(s: Services = Depends(get_services)):
    existing = {c["question"] for c in s.regression_repo.list_cases()}
    added = [s.regression_repo.create_case(**c) for c in json.loads(REGRESSION_SAMPLES.read_text())
             if c["question"] not in existing]
    return {"added": len(added)}


@router.delete("/api/regression/cases/{case_id}", tags=["Regression"], status_code=204)
def delete_regression_case(case_id: int, s: Services = Depends(get_services)):
    if not s.regression_repo.delete_case(case_id):
        raise HTTPException(404, "Case not found")


@router.post("/api/regression/run", tags=["Regression"], summary="Re-run saved cases and compare with previous run")
def regression_run(req: RegressionRunRequest | None = None, s: Services = Depends(get_services)):
    if len(s.kb.store) == 0:
        raise HTTPException(409, "The knowledge base is empty. Upload documents or load the samples first.")
    try:
        return s.regression.run(s.cfg(), req.case_ids if req else None)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/api/regression/runs", tags=["Regression"])
def regression_runs(s: Services = Depends(get_services)):
    return s.regression_repo.list_runs()


@router.get("/api/regression/runs/{run_id}", tags=["Regression"])
def regression_run_detail(run_id: int, s: Services = Depends(get_services)):
    run = s.regression_repo.get_run(run_id)
    if not run:
        raise HTTPException(404, "Run not found")
    return run


# ---- dashboard ---------------------------------------------------------------
@router.get("/api/dashboard", tags=["Dashboard"], summary="Aggregated statistics with optional filters")
def dashboard(date_from: str | None = None, date_to: str | None = None, document_id: int | None = None,
              label: Label | None = None, s: Services = Depends(get_services)):
    filters = dict(date_from=date_from, date_to=date_to, document_id=document_id, label=label)
    stats = s.evals.stats(**filters)
    docs = s.kb.list_documents()
    recent, _ = s.evals.list(10, 0, **filters)
    runs = s.regression_repo.list_runs()
    sec = s.security_repo.latest()
    return {
        **stats,
        "total_documents": sum(d["status"] == "indexed" for d in docs),
        "total_chunks": len(s.kb.store),
        "documents": [{"id": d["id"], "filename": d["filename"]} for d in docs],
        "recent_evaluations": recent,
        "regression": {"latest": runs[0] if runs else None, "history": runs[:10][::-1]},
        "security": {"passed": sec["passed"], "total": sec["total"], "created_at": sec["created_at"]} if sec else None,
    }


# ---- settings ----------------------------------------------------------------
@router.get("/api/settings", tags=["Settings"], summary="Pipeline settings and system status")
def get_settings_route(s: Services = Depends(get_services)):
    cfg = s.cfg()
    return {
        "pipeline": cfg,
        "system": {
            "embedding_model": s.embedder.name, "embedding_dim": s.embedder.dim,
            "nli_model": s.nli.name if s.nli else None,
            "contradiction_method": "NLI cross-encoder + numeric check" if s.nli else "heuristic (numeric + negation)",
            "classifier": s.classifier.info(),
            "ollama": ollama_status(s.settings.ollama_base_url),
            "ollama_base_url": s.settings.ollama_base_url,
            "indexed_chunks": len(s.kb.store),
        },
    }


@router.put("/api/settings", tags=["Settings"], summary="Update pipeline settings")
def update_settings(req: SettingsUpdate, s: Services = Depends(get_services)):
    values = {k: v for k, v in req.model_dump().items() if v is not None}
    merged = {**s.cfg(), **values}
    if merged["chunk_overlap"] >= merged["chunk_size"]:
        raise HTTPException(422, "chunk_overlap must be smaller than chunk_size")
    needs_reindex = any(k in values and values[k] != s.cfg()[k] for k in ("chunk_size", "chunk_overlap"))
    return {"pipeline": s.pipeline_settings.update(values), "reindex_required": needs_reindex}
