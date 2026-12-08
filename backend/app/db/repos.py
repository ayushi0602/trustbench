"""Repositories for evaluations, regression tests and security runs."""
from __future__ import annotations

import json

from app.db.database import Database, dumps


def _eval_row(r: dict, full: bool = False) -> dict:
    out = {
        "id": r["id"], "question": r["question"], "answer": r["answer"], "answer_mode": r["answer_mode"],
        "source": r["source"], "overall_score": r["overall_score"], "label": r["label"],
        "label_source": r["label_source"], "primary_failure": r["primary_failure"], "created_at": r["created_at"],
        "scores": json.loads(r["metrics_json"])["scores"],
    }
    if full:
        out["evaluation"] = json.loads(r["metrics_json"])
        out["attribution"] = json.loads(r["failure_json"])
        out["retrieved"] = json.loads(r["retrieved_json"])
        out["label_probabilities"] = json.loads(r["label_probabilities_json"]) if r["label_probabilities_json"] else None
    return out


class EvaluationRepo:
    def __init__(self, db: Database):
        self.db = db

    def save(self, question: str, answer: str, answer_mode: str, source: str, ev: dict, retrieved: list[dict]) -> int:
        cls = ev["classification"]
        metrics = {k: v for k, v in ev.items() if k not in ("attribution", "classification")}
        doc_ids = sorted({r["document_id"] for r in retrieved if "document_id" in r})
        with self.db.tx() as c:
            cur = c.execute(
                """INSERT INTO evaluations(question, answer, answer_mode, source, metrics_json, overall_score, label,
                   label_source, label_probabilities_json, failure_json, primary_failure, retrieved_json, document_ids)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (question, answer, answer_mode, source, dumps(metrics), ev["overall_score"], cls["label"],
                 cls["source"], dumps(cls["probabilities"]) if cls["probabilities"] else None,
                 dumps(ev["attribution"]), ev["attribution"]["primary"], dumps(retrieved),
                 "," + ",".join(map(str, doc_ids)) + "," if doc_ids else ""),
            )
            return cur.lastrowid

    @staticmethod
    def _filters(date_from=None, date_to=None, document_id=None, label=None, source=None, failure=None):
        where, params = [], []
        if date_from:
            where.append("date(created_at) >= date(?)")
            params.append(date_from)
        if date_to:
            where.append("date(created_at) <= date(?)")
            params.append(date_to)
        if document_id:
            where.append("document_ids LIKE ?")
            params.append(f"%,{int(document_id)},%")
        if label:
            where.append("label = ?")
            params.append(label)
        if source:
            where.append("source = ?")
            params.append(source)
        if failure:
            where.append("primary_failure = ?")
            params.append(failure)
        return (" WHERE " + " AND ".join(where)) if where else "", params

    def list(self, limit: int = 50, offset: int = 0, **filters) -> tuple[list[dict], int]:
        w, p = self._filters(**filters)
        total = self.db.query_one(f"SELECT COUNT(*) n FROM evaluations{w}", p)["n"]
        rows = self.db.query(f"SELECT * FROM evaluations{w} ORDER BY id DESC LIMIT ? OFFSET ?", p + [limit, offset])
        return [_eval_row(r) for r in rows], total

    def get(self, eval_id: int) -> dict | None:
        r = self.db.query_one("SELECT * FROM evaluations WHERE id=?", (eval_id,))
        return _eval_row(r, full=True) if r else None

    def delete(self, eval_id: int) -> bool:
        with self.db.tx() as c:
            return bool(c.execute("DELETE FROM evaluations WHERE id=?", (eval_id,)).rowcount)

    def failures(self, limit: int = 100, **filters) -> list[dict]:
        w, p = self._filters(**filters)
        w = (w + " AND " if w else " WHERE ") + "primary_failure IS NOT NULL"
        rows = self.db.query(f"SELECT * FROM evaluations{w} ORDER BY id DESC LIMIT ?", p + [limit])
        return [_eval_row(r, full=True) for r in rows]

    def stats(self, **filters) -> dict:
        w, p = self._filters(**filters)
        agg = self.db.query_one(f"SELECT COUNT(*) n, AVG(overall_score) avg FROM evaluations{w}", p)
        labels = {r["label"]: r["n"] for r in self.db.query(f"SELECT label, COUNT(*) n FROM evaluations{w} GROUP BY label", p)}
        fw = (w + " AND " if w else " WHERE ") + "primary_failure IS NOT NULL"
        failures = self.db.query(
            f"SELECT primary_failure category, COUNT(*) n FROM evaluations{fw} GROUP BY primary_failure ORDER BY n DESC", p)
        rows = self.db.query(f"SELECT date(created_at) d, metrics_json FROM evaluations{w} ORDER BY id", p)
        by_day: dict[str, list] = {}
        for r in rows:
            by_day.setdefault(r["d"], []).append(json.loads(r["metrics_json"])["scores"])
        trend = [{"date": d, "count": len(v),
                  **{k: round(sum(s[k] for s in v) / len(v), 4) for k in
                     ("retrieval_relevance", "evidence_coverage", "citation_coverage", "factual_consistency",
                      "context_sufficiency")}}
                 for d, v in sorted(by_day.items())]
        # Per-evaluation series (last 50) for a finer-grained trend line.
        recent_series = [{"id": r["id"], **json.loads(r["metrics_json"])["scores"], "overall": r["overall_score"]}
                         for r in self.db.query(f"SELECT id, metrics_json, overall_score FROM evaluations{w} "
                                                f"ORDER BY id DESC LIMIT 50", p)][::-1]
        return {
            "total_evaluations": agg["n"], "average_reliability": round(agg["avg"], 4) if agg["avg"] is not None else None,
            "label_distribution": {k: labels.get(k, 0) for k in ("Reliable", "Needs Review", "Unreliable")},
            "failure_categories": failures, "daily_trend": trend, "series": recent_series,
        }


class RegressionRepo:
    def __init__(self, db: Database):
        self.db = db

    def create_case(self, name: str, question: str, expected_answer: str, expected_sources: list[str]) -> dict:
        with self.db.tx() as c:
            cid = c.execute("INSERT INTO regression_cases(name, question, expected_answer, expected_sources) VALUES(?,?,?,?)",
                            (name, question, expected_answer, json.dumps(expected_sources))).lastrowid
        return self.get_case(cid)

    def get_case(self, cid: int) -> dict | None:
        r = self.db.query_one("SELECT * FROM regression_cases WHERE id=?", (cid,))
        if r:
            r["expected_sources"] = json.loads(r["expected_sources"])
        return r

    def list_cases(self) -> list[dict]:
        rows = self.db.query(
            """SELECT c.*, (SELECT status FROM regression_results rr WHERE rr.case_id=c.id ORDER BY rr.id DESC LIMIT 1) last_status,
                      (SELECT overall_score FROM regression_results rr WHERE rr.case_id=c.id ORDER BY rr.id DESC LIMIT 1) last_score
               FROM regression_cases c ORDER BY c.id""")
        for r in rows:
            r["expected_sources"] = json.loads(r["expected_sources"])
        return rows

    def delete_case(self, cid: int) -> bool:
        with self.db.tx() as c:
            return bool(c.execute("DELETE FROM regression_cases WHERE id=?", (cid,)).rowcount)

    def last_result(self, case_id: int) -> dict | None:
        return self.db.query_one("SELECT * FROM regression_results WHERE case_id=? ORDER BY id DESC LIMIT 1", (case_id,))

    def save_run(self, config: dict, results: list[dict]) -> int:
        counts = {s: sum(r["status"] == s for r in results) for s in ("passed", "failed", "needs_review")}
        with self.db.tx() as c:
            run_id = c.execute(
                "INSERT INTO regression_runs(config_json, passed, failed, needs_review, regressions) VALUES(?,?,?,?,?)",
                (json.dumps(config), counts["passed"], counts["failed"], counts["needs_review"],
                 sum(r["is_regression"] for r in results))).lastrowid
            c.executemany(
                """INSERT INTO regression_results(run_id, case_id, evaluation_id, answer, overall_score, label,
                   answer_similarity, source_hit, status, previous_score, score_delta, is_regression, notes)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                [(run_id, r["case_id"], r["evaluation_id"], r["answer"], r["overall_score"], r["label"],
                  r["answer_similarity"], int(r["source_hit"]), r["status"], r["previous_score"], r["score_delta"],
                  int(r["is_regression"]), r["notes"]) for r in results])
        return run_id

    def list_runs(self) -> list[dict]:
        rows = self.db.query("SELECT * FROM regression_runs ORDER BY id DESC")
        for r in rows:
            r["config"] = json.loads(r.pop("config_json"))
        return rows

    def get_run(self, run_id: int) -> dict | None:
        run = self.db.query_one("SELECT * FROM regression_runs WHERE id=?", (run_id,))
        if not run:
            return None
        run["config"] = json.loads(run.pop("config_json"))
        run["results"] = self.db.query(
            """SELECT rr.*, c.name, c.question, c.expected_answer, e.primary_failure
               FROM regression_results rr JOIN regression_cases c ON c.id = rr.case_id
               LEFT JOIN evaluations e ON e.id = rr.evaluation_id WHERE rr.run_id=? ORDER BY rr.case_id""", (run_id,))
        for r in run["results"]:
            r["source_hit"] = bool(r["source_hit"])
            r["is_regression"] = bool(r["is_regression"])
        return run


class SecurityRepo:
    def __init__(self, db: Database):
        self.db = db

    def save(self, suite: dict) -> int:
        with self.db.tx() as c:
            return c.execute("INSERT INTO security_runs(results_json, passed, total) VALUES(?,?,?)",
                             (dumps(suite), suite["passed"], suite["total"])).lastrowid

    def latest(self) -> dict | None:
        r = self.db.query_one("SELECT * FROM security_runs ORDER BY id DESC LIMIT 1")
        if not r:
            return None
        return {"id": r["id"], "created_at": r["created_at"], **json.loads(r["results_json"])}

    def history(self) -> list[dict]:
        return self.db.query("SELECT id, passed, total, created_at FROM security_runs ORDER BY id DESC LIMIT 20")
