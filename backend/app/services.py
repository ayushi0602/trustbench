"""Service container: builds and wires every component once at startup."""
from dataclasses import dataclass

from fastapi import Request

from app.core.config import Settings
from app.core.logging import get_logger
from app.db.database import Database
from app.db.repos import EvaluationRepo, RegressionRepo, SecurityRepo
from app.db.settings_repo import SettingsRepo
from app.evaluation.metrics import Evaluator
from app.evaluation.nli import NliChecker, load_nli
from app.evaluation.service import EvaluationService
from app.ml.classifier import ReliabilityClassifier
from app.rag.embeddings import Embedder, build_embedder
from app.rag.knowledge_base import KnowledgeBase
from app.rag.pipeline import RagPipeline
from app.regression.runner import RegressionRunner

log = get_logger("services")


@dataclass
class Services:
    settings: Settings
    db: Database
    pipeline_settings: SettingsRepo
    embedder: Embedder
    nli: NliChecker | None
    kb: KnowledgeBase
    pipeline: RagPipeline
    classifier: ReliabilityClassifier
    evaluation: EvaluationService
    evals: EvaluationRepo
    regression_repo: RegressionRepo
    regression: RegressionRunner
    security_repo: SecurityRepo

    def cfg(self) -> dict:
        return self.pipeline_settings.get_all()


def build_services(settings: Settings) -> Services:
    db = Database(settings.db_path)
    embedder = build_embedder(settings.embedding_backend, settings.embedding_model)
    nli = load_nli(settings.nli_model) if settings.nli_enabled else None
    kb = KnowledgeBase(db, embedder)
    pipeline = RagPipeline(kb, embedder, settings.ollama_base_url)
    classifier = ReliabilityClassifier(settings.classifier_path)
    evaluation = EvaluationService(Evaluator(embedder, nli), classifier)
    evals = EvaluationRepo(db)
    regression_repo = RegressionRepo(db)
    log.info("Services ready (embedder=%s, nli=%s, classifier=%s)", embedder.name,
             nli.name if nli else "heuristic", "ml" if classifier.available else "rule_fallback")
    return Services(settings, db, SettingsRepo(db), embedder, nli, kb, pipeline, classifier, evaluation, evals,
                    regression_repo, RegressionRunner(pipeline, evaluation, evals, regression_repo), SecurityRepo(db))


def get_services(request: Request) -> Services:
    return request.app.state.services
