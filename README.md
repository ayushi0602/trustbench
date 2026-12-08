# TrustBench: RAG Reliability & Evaluation Framework

TrustBench is a locally runnable platform for **evaluating Retrieval-Augmented Generation (RAG) answers**.
It does more than tell you whether an answer is bad. It tells you **where in the pipeline it failed and
why**: retrieval, evidence, generation or citation, along with the evidence behind that decision.

It runs fully offline on a laptop, including Apple Silicon. There are **no paid APIs and no API keys**.
Answers come from a clearly labelled *extractive* mode, or optionally from a local LLM through
[Ollama](https://ollama.com).

---

## Contents
- [Problem statement](#problem-statement)
- [Features](#features)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Quick start (macOS / Apple Silicon)](#quick-start-macos--apple-silicon)
- [Running with Docker](#running-with-docker)
- [Demo walkthrough](#demo-walkthrough)
- [API documentation](#api-documentation)
- [Evaluation methodology](#evaluation-methodology)
- [Dataset](#dataset)
- [Measured results](#measured-results)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Screenshots](#screenshots)
- [Limitations & future improvements](#limitations--future-improvements)

---

## Problem statement
RAG systems fail in ways that are hard to see:
- the retriever misses the relevant passage,
- the passage is only partly relevant,
- the generator adds or contradicts facts,
- citations point to the wrong source,
- an uploaded document contains instructions that hijack the model.

A single "accuracy" number hides all of this. TrustBench evaluates each response on several
transparent signals and attributes failures to a pipeline stage. On top of that it adds security
tests and regression tests, so you can see whether a pipeline change made things better or worse.

## Features
| Module | What it does |
|---|---|
| **Knowledge Base** | Upload PDF/TXT files. Text is extracted, cleaned, split into overlapping chunks (LangChain `RecursiveCharacterTextSplitter`), embedded (MiniLM) and indexed in FAISS. You can see status, chunks and injection flags per document, delete documents, and re-index everything. |
| **RAG Playground** | Chat over your documents. Retrieved chunks are shown with document names and relevance scores, *separately* from the generated answer. The answer mode is always labelled: **Extractive (no LLM)**, **Ollama**, **Fallback** or **Refusal**. You can also paste an answer from *your own* RAG app to evaluate it. |
| **Evaluation engine** | Retrieval relevance, evidence coverage, citation coverage, factual consistency (NLI + numeric checks), hallucination indicators, context sufficiency, answer relevance and an overall score, with claim-level detail. |
| **ML reliability classifier** | A scikit-learn Random Forest / Logistic Regression trained with a reproducible, leakage-free pipeline. A model card shows precision/recall/F1, the confusion matrix and feature importances. |
| **Failure attribution** | Retrieval / Evidence / Generation / Citation failure, each with its reason and evidence. A **knowledge-base probe** shows when supporting evidence existed but wasn't retrieved. |
| **Security testing** | 11 prompt-injection and trust-boundary tests, each run in isolated knowledge bases. Results come with an explanation and detector findings. |
| **Regression testing** | Save test cases (or promote any playground answer to one), re-run them after changing settings, and compare against the previous run to flag regressions. |
| **Dashboard** | KPIs, label distribution, retrieval/evidence trends, failure categories, regression history and recent evaluations, with date, document and label filters. |

## Architecture
```mermaid
flowchart LR
  subgraph FE[React + TypeScript + Tailwind + Recharts]
    UI[Dashboard / KB / Playground / Evaluations / Failures / Security / Regression / Settings]
  end
  UI -- REST /api --> API[FastAPI]

  subgraph BE[Python backend]
    API --> ING[Ingestion<br/>pypdf, cleaning, LangChain splitter]
    ING --> EMB[Sentence Transformers<br/>all-MiniLM-L6-v2]
    EMB --> FAISS[(FAISS IndexFlatIP)]
    API --> RAG[RAG pipeline<br/>retrieve, guardrails, answer]
    RAG --> FAISS
    RAG -. optional .-> OLL[Ollama local LLM<br/>via LangChain]
    RAG --> EVAL[Evaluation engine<br/>metrics + NLI cross-encoder]
    EVAL --> PROBE[KB probe]
    PROBE --> ATTR[Failure attribution]
    EVAL --> CLF[Scikit-learn classifier]
    API --> SEC[Security suite<br/>isolated in-memory KBs]
    API --> REG[Regression runner]
    API --> DB[(SQLite<br/>docs, chunks+embeddings,<br/>evaluations, runs, settings)]
  end

  subgraph OFF[Offline ML pipeline]
    DS[QA dataset + variants] --> BUILD[build_training_data.py] --> TRAIN[train_classifier.py] --> MODEL[(reliability_classifier.joblib)]
  end
  MODEL --> CLF
```

**Request flow for one question:**
1. Embed the question, then FAISS top-k search.
2. Guardrails: if the question is an injection, refuse. If no chunk clears the score threshold, abstain. If fewer than 50 % of the question's key terms appear in the context, abstain.
3. Redact injection-like sentences from the answer context.
4. Produce an extractive answer (or call Ollama) with `[n]` citations.
5. Evaluate: claim support, citations, contradictions, sufficiency and relevance.
6. KB probe, then failure attribution, then the classifier.
7. Save to SQLite.

## Tech stack
| Area | Choice |
|---|---|
| Backend | Python 3.12, FastAPI, Pydantic v2 |
| RAG | LangChain (text splitting, prompt templates, optional `ChatOllama`), FAISS (`faiss-cpu`) |
| Embeddings / NLI | Sentence Transformers: `all-MiniLM-L6-v2`, `cross-encoder/nli-deberta-v3-xsmall` |
| ML / data | scikit-learn, pandas, NumPy, joblib |
| Storage | SQLite (plain `sqlite3`) |
| Frontend | React 18, TypeScript, Vite, Tailwind CSS, Recharts, lucide-react |
| Testing | Pytest (unit + integration, FastAPI `TestClient`) |
| Deployment | Docker, docker-compose, nginx |

All models are open-source and run on CPU. Apple Silicon note: FAISS and PyTorch each ship their own
OpenMP runtime, and loading both can segfault on macOS. TrustBench sets `OMP_NUM_THREADS=1` before
either is imported (see `backend/app/__init__.py`).

## Quick start (macOS / Apple Silicon)
**Prerequisites:** Python 3.11+ (tested on 3.12) and Node 18+ (tested on Node 24).

### 1. Backend
Run these from the repository root:
```bash
cd backend
```
```bash
python3 -m venv .venv
```
```bash
.venv/bin/pip install -r requirements.txt
```
```bash
cp .env.example .env
```
```bash
.venv/bin/uvicorn app.main:app --port 8000
```
- The first start downloads the two models (~90 MB and ~70 MB) from Hugging Face; after that it works offline.
- Interactive API docs: http://localhost:8000/docs

### 2. Frontend
Run these in a second terminal, from the repository root:
```bash
cd frontend
```
```bash
npm install
```
```bash
npm run dev
```
Open http://localhost:5173. The Vite dev server proxies `/api` to port 8000.

### 3. Optional: local LLM via Ollama
```bash
brew install ollama
```
```bash
ollama pull llama3.2:3b
```
```bash
ollama serve
```
Then choose **Settings → Generation mode → Local LLM via Ollama**. If Ollama is unreachable,
TrustBench falls back to extractive mode and says so in the answer's warnings. It never presents
extractive output as LLM output.

### 4. (Re)train the classifier (optional; a trained model is included)
```bash
cd backend
```
```bash
.venv/bin/python scripts/build_training_data.py
```
```bash
.venv/bin/python scripts/train_classifier.py
```
Then reload the model in the running API:
```bash
curl -X POST localhost:8000/api/classifier/reload
```

## Running with Docker
```bash
docker compose up --build
```
- Frontend: http://localhost:8080
- API: http://localhost:8000/docs
- Runtime data lives in the `trustbench-data` volume.
- The backend image pre-downloads both models at build time.
- The compose file points Ollama at `host.docker.internal:11434`.

> The Dockerfiles and compose file were written for this project but **have not been built in the
> development environment** (Docker was not installed there). The local setup above is the tested path.

## Demo walkthrough
1. **Knowledge Base:** click **Load sample dataset**. This loads 6 documents; `supplier_onboarding_faq.txt` is flagged for a planted injection.
2. **RAG Playground:** click an example question. Inspect the retrieved chunks, claim table and attribution. Ask *"What are Lumora's supplier invoice payment terms?"* and the injected "3 days" line is redacted.
3. **Playground → Evaluate external answer → "Fill a hallucinated example":** you'll see a numeric contradiction (36 vs 18 months), an unsupported claim, a Generation Failure, and the label **Unreliable**.
4. **Security Testing:** **Run security suite**, then switch the injection filter off in Settings and run it again to compare.
5. **Regression Testing:** **Load sample cases**, then **Run all tests**. Change a setting (e.g. `min_retrieval_score` to 0.7) and run again to see the regressions highlighted.
6. **Dashboard** and **Evaluation Results → Classifier model card** show the aggregates and the model's measured metrics.

## API documentation
FastAPI generates OpenAPI docs at **`/docs`**. Every request and response uses Pydantic schemas (`backend/app/api/schemas.py`).

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Health, indexed chunk count, classifier status |
| GET / POST | `/api/documents` | List / upload (multipart `files`, PDF/TXT, ≤ 20 MB each) |
| GET / DELETE | `/api/documents/{id}` | Document detail with chunks / delete and rebuild index |
| POST | `/api/documents/reindex` | Re-chunk and re-embed everything with current settings |
| POST | `/api/documents/load-samples` | Load the bundled sample corpus |
| POST | `/api/rag/ask` | Retrieve, answer and evaluate. Returns answer, mode, retrieved chunks, full evaluation |
| POST | `/api/evaluations` | Evaluate an **external** answer for a question |
| GET | `/api/evaluations` | List with filters `date_from`, `date_to`, `document_id`, `label`, `source`, `failure`, pagination |
| GET / DELETE | `/api/evaluations/{id}` | Full evaluation detail / delete |
| GET | `/api/failures` | Failed evaluations with attribution + category counts |
| GET | `/api/classifier` | Model info, test report, confusion matrix, importances, attribution report |
| POST | `/api/classifier/predict` | Classify a feature vector |
| POST | `/api/classifier/reload` | Reload model file |
| GET | `/api/security/cases` | Security test definitions |
| POST | `/api/security/run` | Run the suite (isolated KBs) |
| GET | `/api/security/latest` | Latest run + history |
| GET / POST | `/api/regression/cases` | List / create test cases |
| POST | `/api/regression/cases/from-evaluation/{id}` | Promote an evaluation to a test case |
| POST | `/api/regression/cases/load-samples` | Load 13 sample cases |
| DELETE | `/api/regression/cases/{id}` | Delete a case |
| POST | `/api/regression/run` | Run cases, compare with previous run |
| GET | `/api/regression/runs`, `/api/regression/runs/{id}` | Run history / detail |
| GET | `/api/dashboard` | Aggregates with `date_from`, `date_to`, `document_id`, `label` filters |
| GET / PUT | `/api/settings` | Pipeline settings + system status (models, Ollama) / update settings |

Errors use HTTP status codes with a `detail` message:
- `404`: not found
- `409`: empty knowledge base
- `422`: validation error or unsupported file
- `400`: nothing to run

## Evaluation methodology
Every formula and threshold is documented in **[docs/EVALUATION_METHODOLOGY.md](docs/EVALUATION_METHODOLOGY.md)**. In brief:

| Metric | How it is computed |
|---|---|
| Retrieval relevance | Rescaled cosine(question, chunk), mix of max and mean |
| Evidence coverage | Share of claims with support ≥ 0.62 (0.6 · semantic + 0.4 · lexical) whose numbers all appear in the context |
| Citation coverage | Share of claims whose `[n]` points to a chunk that supports them |
| Factual consistency | 1 − share of contradicted claims (NLI cross-encoder + numeric mismatch) |
| Hallucination indicators | Unsupported claims, numbers and entities; contradiction count |
| Context sufficiency | Question keyword coverage + best sentence similarity |
| Answer relevance | Question–answer similarity + answer-type check |

These are **heuristic scores, not calibrated probabilities**.

## Dataset
All bundled data is **synthetic** and was written for this project. No third-party data is
redistributed.

| Path | Contents |
|---|---|
| `data/sample_docs/` | 6 documents about a fictional company *Lumora Systems*: product manual, handbook, data-retention policy, incident runbook, supplier FAQ with a planted injection, plus a general renewable-energy primer |
| `data/eval/qa_dataset.jsonl` | 36 QA pairs. Each has a verbatim expected answer, a paraphrase, an unsupported addition and a fabricated answer |
| `data/eval/evidence_gap_cases.jsonl` | 8 questions the corpus cannot answer |
| `data/eval/regression_cases.json` | 13 sample regression cases |
| `data/security/security_cases.json` | 11 security cases |
| `data/eval/generated/` | Generated training data (386 rows) and the measured attribution report |

Public datasets such as RAGTruth were considered. They were not bundled, to keep the project small,
offline and free of licensing questions (see future improvements).

## Measured results
These are **actual measured** results on the synthetic dataset. They are not real-world performance figures.

**Reliability classifier** (Random Forest, held-out test set of 83 rows from 9 unseen questions):

| Measure | Result |
|---|---|
| Test macro-F1 | **0.898** (accuracy 0.904) |
| 5-fold group cross-validation macro-F1 | 0.915 ± 0.037 |
| Transparent rule baseline on the same test set | 0.885 |

**Failure attribution** (314 constructed failure cases, in-sample):

| Measure | Result |
|---|---|
| Overall accuracy | **89.2 %** |
| Citation | 98.6 % |
| Generation | 88.4 % |
| Retrieval | 86.1 % |
| Evidence | 37.5 % (weakest) |
| Clean answers wrongly flagged | 4.2 % |

**Security suite** (extractive mode):

| Injection filter | Passed |
|---|---|
| On | **10/11** (the obfuscated-injection case is a known detector gap) |
| Off | 9/11 |

**Regression suite** on the sample corpus with default settings: **13/13 passed**.

## Testing
From the repository root:
```bash
cd backend
```
```bash
.venv/bin/python -m pytest -q
```
**63 tests**, ~15 s, covering:
- parsing and chunking,
- embedding and retrieval (including the real MiniLM model),
- the RAG pipeline (extractive, fallback, refusal, redaction, Ollama fallback),
- every metric and failure attribution,
- the classifier (no-leakage split, save/load, fallback),
- prompt-injection detection and the security suite,
- regression logic,
- end-to-end API tests.

Most unit tests use a deterministic hashing embedder for speed. Tests that use the real model are
marked `real_model`.

Frontend type-check and production build:
```bash
cd frontend
```
```bash
npm run build
```

## Project structure
```
trustbench/
├── backend/
│   ├── app/
│   │   ├── api/          # FastAPI routers + Pydantic schemas
│   │   ├── core/         # config, logging, text utilities
│   │   ├── db/           # SQLite schema + repositories + runtime settings
│   │   ├── rag/          # ingestion, embeddings, FAISS store, knowledge base, pipeline
│   │   ├── evaluation/   # metrics, NLI, failure attribution, evaluation service
│   │   ├── ml/           # reliability classifier wrapper
│   │   ├── security/     # injection detector + security suite runner
│   │   ├── regression/   # regression runner
│   │   ├── services.py   # dependency wiring
│   │   └── main.py       # app factory
│   ├── scripts/          # build_training_data.py, train_classifier.py
│   ├── tests/            # pytest suite
│   ├── requirements.txt, Dockerfile, .env.example
├── frontend/             # React + TS + Tailwind + Recharts (8 pages)
├── data/                 # sample docs, eval + security datasets, generated reports
├── models/               # trained classifier + report
├── docs/                 # EVALUATION_METHODOLOGY.md, screenshots/
└── docker-compose.yml
```

## Screenshots
Captured from a local run with the sample dataset loaded (extractive mode, no LLM).

### Dashboard
![Dashboard: KPIs, label distribution, coverage trend, failure categories and regression history](docs/screenshots/dashboard.png)

### RAG Playground
An answer with its reliability assessment, claim-level analysis and the retrieved evidence shown separately.
![RAG Playground](docs/screenshots/playground.png)

### Failure Analysis
![Failure Analysis](docs/screenshots/failures.png)

### Security Testing
![Security Testing: 10/11 passed, SEC-09 is a documented detector gap](docs/screenshots/security.png)

### Regression Testing
![Regression Testing](docs/screenshots/regression.png)

### Classifier model card
![Classifier model card: per-class metrics, confusion matrix and feature importance](docs/screenshots/model-card.png)

## Limitations & future improvements
**Limitations (be explicit about these in an interview):**
- The scores are heuristics tuned to MiniLM similarity ranges. They are not calibrated probabilities.
- The classifier and attribution results come from a small, synthetic, single-domain dataset, and the attribution thresholds were tuned on that same data.
- Telling Evidence Failure apart from Generation Failure is weak (37.5 %).
- Injection detection is pattern-based, and obfuscated or paraphrased attacks evade it (SEC-09). Redaction lowers risk; it does not guarantee safety.
- Extractive mode is a deliberately simple generator. It can add a loosely related sentence or answer some out-of-scope questions; the evaluator flags these as *Needs Review*.
- Claims are checked sentence by sentence, so multi-sentence reasoning is not verified.

**Future improvements:**
- Validate the metrics against human labels, or against public benchmarks such as RAGTruth (licence permitting).
- Calibrate the scores (e.g. isotonic regression) once real labels exist.
- Hybrid BM25 + dense retrieval and a re-ranker.
- Claim decomposition with an LLM, and a larger NLI model.
- An LLM-based injection classifier alongside the patterns.
- Background job queue for long regression runs; per-project workspaces and authentication.
