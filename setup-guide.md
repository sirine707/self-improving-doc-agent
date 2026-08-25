# Self-Improving Document Intelligence Agent — Setup Guide

**Stack:** Docker (Neo4j, Qdrant, Redis, FastAPI, Celery, Streamlit) running **locally** (Docker Desktop) · Google Colab for GPU (DPO fine-tuning) · Inspect AI for evals · DVC for data versioning

---

## Summary — what we're actually doing, step by step

- **Data (done):**
  - Pulled a slice of the **Material Contracts Corpus** (Stanford MCC) — real SEC contracts (Employment + Services labels, filtered by year/text search) as the raw ingestion corpus, with `metadata.csv` + matching `.htm` documents.
  - Downloaded **CUAD v1** — 510 expert-labeled contracts, ~13,000 clause annotations — as the gold-labeled eval set.
  - Versioned both with DVC.

- **Environment:**
  - Run everything **locally** via Docker Compose (Neo4j, Qdrant, Redis, FastAPI, Celery worker, Streamlit) instead of Codespaces.
  - Reserve **Google Colab** only for the one GPU-bound step: DPO fine-tuning.

- **Stage 1 — Ingestion & cross-reference resolution:**
  - Define Pydantic schemas for Document, Clause, Reference-edge, Correction, Eval-run.
  - Write Neo4j constraints/migrations before any writes.
  - Extract structured elements from MCC contracts (Unstructured.io).
  - Resolve fuzzy/implicit references via Qdrant embedding search; resolve exact references via Neo4j graph lookup.
  - Build the first Inspect AI eval task against CUAD v1 to score extraction/resolution accuracy.

- **Stage 2 — Agent reasoning:**
  - Build a LangGraph agent that traverses the graph, answers questions, and returns a structured citation trail.
  - Add an Inspect AI scorer for citation faithfulness, not just answer correctness.

- **Stage 3 — Human correction capture:**
  - Minimal Streamlit review UI where a reviewer approves or corrects an agent answer + citations.
  - Log corrections in a structured schema, auto-tagged by failure category (extraction / resolution / reasoning).

- **Stage 4 — Closed-loop learning:**
  - **Fact propagation (no training):** on correction, update the graph node and re-run any other case that touched it, via a Redis/Celery worker.
  - **DPO fine-tuning (Colab, GPU):** export corrections as preference pairs, fine-tune a LoRA adapter with TRL, log to W&B, pull the adapter back.
  - Regression-eval every past corrected case before promoting a new adapter; shadow-mode test against production before switching over.

- **Throughout:**
  - Every write goes through a repository layer (never raw Cypher/Qdrant calls scattered in business logic).
  - Every dataset and eval run is versioned and tagged with git commit + dataset version.
  - Inspect AI evals run in CI, not just manually.

---

## 0. Repo structure

```
brain-doc-agent/
├── docker-compose.yml
├── docker-compose.override.yml       # local dev overrides
├── .env.example                      # never commit real .env
├── .gitignore
├── README.md
├── config/
│   ├── settings.py                   # pydantic-settings, env-driven config
│   └── logging.yaml
├── data/
│   ├── raw/                          # untouched source docs (gitignored, use DVC)
│   ├── processed/                    # extracted JSON, versioned
│   └── schemas/                      # JSON Schema / Pydantic models for every data object
├── src/
│   ├── ingestion/                    # Stage 1
│   ├── agent/                        # Stage 2 (LangGraph)
│   ├── review/                       # Stage 3 (Streamlit)
│   ├── training/                     # Stage 4B (DPO scripts, run on Colab)
│   └── propagation/                  # Stage 4A worker
├── evals/
│   ├── tasks/                        # Inspect AI Task definitions
│   ├── scorers/
│   └── datasets/                     # gold-labeled eval sets, versioned
├── notebooks/
│   └── colab_dpo_training.ipynb
├── infra/
│   ├── neo4j/                        # constraints, indexes as .cypher migration files
│   └── qdrant/                       # collection schema definitions
└── tests/
```

Config separated from code, schemas as first-class artifacts, data pipelines versioned — not scripts scattered in a notebook.

---

## 1. Data & metadata schemas (define before writing any pipeline code)

| Object | Key fields |
|---|---|
| **Document node** | `doc_id, doc_type, source_filename, ingestion_timestamp, version, checksum(sha256), page_count, ocr_confidence, extraction_method` |
| **Clause/section node** | `node_id, doc_id, page_number, bbox, text, extracted_at, extractor_model_version, confidence_score, is_superseded, superseded_by, superseded_at` |
| **Reference edge** | `source_node_id, target_node_id, reference_type(cites/supersedes/amends), resolution_method(exact/fuzzy), resolution_confidence, resolved_at, resolver_model_version` |
| **Correction record** | `case_id, question, agent_answer, agent_citations, corrected_answer, corrected_citations, failure_category, reviewer_id, corrected_at, graph_snapshot_id` |
| **Eval run** | `run_id, model_version, adapter_version, dataset_version, git_commit_sha, timestamp, metrics{}` |

Every record carries provenance metadata (who/what produced it, when, with what model version). Write these as `src/schemas/*.py` before any Stage 1 code.

---

## 2. Docker Compose — the persistent, non-GPU stack (local)

Install **Docker Desktop** (Mac/Windows/Linux) if not already installed. Everything below runs on your machine — no Codespaces needed.

```yaml
services:
  neo4j:
    image: neo4j:5-community
    environment:
      - NEO4J_AUTH=neo4j/${NEO4J_PASSWORD}
      - NEO4J_PLUGINS=["apoc"]
    volumes: [neo4j_data:/data]
    ports: ["7474:7474", "7687:7687"]

  qdrant:
    image: qdrant/qdrant
    volumes: [qdrant_data:/qdrant/storage]
    ports: ["6333:6333"]

  redis:
    image: redis:7          # Stage 4A propagation queue (Celery broker)
    volumes: [redis_data:/data]

  api:
    build: ./src
    env_file: .env
    depends_on: [neo4j, qdrant, redis]
    ports: ["8000:8000"]

  worker:
    build: ./src
    command: celery -A propagation.worker worker
    depends_on: [redis, neo4j]

  review-ui:
    build: ./src/review
    ports: ["8501:8501"]
    depends_on: [api]

volumes:
  neo4j_data:
  qdrant_data:
  redis_data:
```

Run locally: `docker compose up` from the repo root. This is the entire non-GPU system, one command. Data persists in Docker volumes across restarts (`docker compose down` keeps volumes; `docker compose down -v` wipes them).

---

## 3. Secrets & config

- `.env` (gitignored, copied from `.env.example`), loaded via `pydantic-settings`. Never commit the real `.env`.
- Separate config per environment (`dev`, `eval`, `prod`) even if `prod` is nominal — shows environment separation.

---

## 4. Data versioning — DVC

```bash
dvc init
dvc remote add -d storage <s3-or-gdrive-bucket>
dvc add data/raw data/processed evals/datasets
git add data/raw.dvc data/processed.dvc .gitignore
```
Ties every eval run and training run to a specific dataset version (`eval_run.dataset_version` in the schema references this).

---

## 5. Neo4j schema migrations

Don't create nodes ad hoc from Python — write explicit constraint/index migrations:

```cypher
-- infra/neo4j/001_init.cypher
CREATE CONSTRAINT node_id_unique IF NOT EXISTS FOR (n:Clause) REQUIRE n.node_id IS UNIQUE;
CREATE INDEX doc_id_idx IF NOT EXISTS FOR (n:Clause) ON (n.doc_id);
```
Run on container startup via a small init script. Schema-as-code, not implicit.

---

## 6. Stage 1 — Ingestion

- `src/ingestion/extract.py` (Unstructured.io + VLM calls), `src/ingestion/resolve.py` (fuzzy resolution via Qdrant).
- Structured JSON logging (`logging.yaml`) — not print statements.
- Write to Neo4j/Qdrant only through a repository layer (`src/ingestion/graph_repo.py`) — never raw Cypher scattered through business logic. Keeps the propagation worker (Stage 4A) reusable.

---

## 7. Inspect AI eval harness (set up early, not last)

```bash
pip install inspect-ai
```
- `evals/tasks/reference_resolution.py` — run against the DVC-versioned gold set.
- Log results with `run_id` + `git_commit_sha` + `dataset_version` attached.
- Wire into a GitHub Action so eval runs automatically on every PR touching `src/ingestion/` — eval as a CI gate, not a manual notebook check.

---

## 8. Stage 2 (agent) & Stage 3 (review UI)

- Agent: `src/agent/graph.py` (LangGraph), tools call `graph_repo.py`.
- Review UI: `src/review/app.py` (Streamlit), writes through `src/review/correction_repo.py`.

---

## 9. Stage 4A — Propagation worker

Celery worker consuming from Redis, triggered on correction submission, re-queries affected cases via Cypher, re-runs the agent, updates records. Test with a synthetic correction first.

---

## 10. Stage 4B — DPO training on Colab

```bash
# Locally
python src/training/export_dpo_dataset.py --out data/processed/dpo_pairs_v1.jsonl
dvc add data/processed/dpo_pairs_v1.jsonl && git commit -m "dpo dataset v1"
```
Push to the DVC remote. In `notebooks/colab_dpo_training.ipynb`, pull that exact versioned file, run TRL `DPOTrainer` with LoRA, log to W&B, push the adapter to a private HF Hub repo (or back to DVC) tagged with the dataset version it came from.

---

## 11. Regression + shadow-mode eval

Back on your local machine: pull the adapter, point `agent_solver` at it (temporary vLLM endpoint on Colab/RunPod, or CPU for a small quantized test). Run `regression_eval` and shadow-mode comparison through Inspect AI, gate promotion on results.

---

## 12. CI

GitHub Actions: on push, run unit tests + Inspect eval suite (non-GPU tasks) + lint (`ruff`/`black`). Reproducible, versioned, gated, logged — the last piece that makes it read as industry-norm rather than a script collection.

---

## Stack summary

| Layer | Tool |
|---|---|
| Orchestration | LangGraph |
| Document extraction | Unstructured.io / LlamaParse + VLM (GPT-4o / Claude / Qwen2-VL) |
| Graph storage | Neo4j |
| Vector storage | Qdrant |
| Queue | Redis + Celery |
| Fine-tuning | Hugging Face TRL (`DPOTrainer`, LoRA via `peft`) |
| Eval harness | Inspect AI |
| Experiment tracking | Weights & Biases |
| Serving | vLLM + FastAPI |
| Data versioning | DVC |
| Dev environment | Local machine, Docker Desktop (Docker Compose) |
| GPU compute | Google Colab |
