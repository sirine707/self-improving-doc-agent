# Self-Improving Document Intelligence Agent — Setup Guide

**Stack:** Docker (Neo4j, Qdrant, Redis, FastAPI, Celery, Streamlit) running **locally** (Docker Desktop) · Google Colab for GPU (DPO fine-tuning) · Inspect AI for evals · DVC for data versioning

**Two parallel tracks, one shared architecture:** this project proves the same ingestion → agent → correction → learning-loop system works across two genuinely different document types, using the right extraction method for each — deterministic parsing where structure is machine-readable, a VLM where it isn't.

| | **Track A — Contracts** | **Track B — Blueprints** |
|---|---|---|
| Raw input | `.htm` SEC contracts (28,817 rows) + 6 stray `.PDF` rows (routed to Track B path) | `.PDF` architectural drawings (not yet pulled) |
| Extraction | Deterministic HTML parsing (no VLM) | VLM, after PDF→image rasterization |
| Node type | `Clause` | `Sheet` |
| Cross-reference example | "Amendment references base agreement" | "Framing detail references floor plan dimensions" |
| Reasoning question | "Does this amendment supersede the non-compete in the base agreement?" | "Does this stair framing satisfy code?" |
| Rule engine | — | `src/rules/`, numeric checks against ICC thresholds |
| Eval backing | CUAD v1, ~13,000 expert labels (clause **classification**); reference resolution needs its own gold set, built from MCC `amend`/`restate` flags | handful of manually spot-checked sheets — too small to gate CI |
| Loop scope | Full: ingestion → agent → corrections → DPO | **Deliberately thin: ingestion + eval only, no DPO** — the eval data doesn't support it yet |

Both tracks share: the same Neo4j graph (different node labels, id-prefixed to avoid collision), the same Qdrant vector index, the same LangGraph agent pattern, the same Streamlit review UI, the same correction schema. Track B stops short of the DPO loop by design — the contrast between tracks is the demonstration, not forced symmetry.

---

## Summary — what we're actually doing, step by step

- **Data:**
  - **Track A (done, verified):** pulled a slice of the **Material Contracts Corpus** (Stanford MCC) — 28,823 rows in `metadata.csv`. **28,817 are `text/html`; 6 are `application/pdf`** — the 6 PDF rows route to Track B's VLM extraction path, not the HTML parser (log this routing decision explicitly at ingest time; don't silently drop or silently misparse them). Downloaded **CUAD v1** (510 expert-labeled contracts, ~13,000 clause annotations) as the gold-labeled eval set.
  - **Track B (not started):** identified Medeek Design sample plansets (e.g. `SHOP4824-A6DB`, ~20 real architectural PDF sheets) as the source — nothing downloaded yet. `data/raw/blueprint_samples/` does not exist. This is next up, not done.
  - Track A data versioned with DVC; Track B to be versioned once pulled.

- **Environment:**
  - Run everything **locally** via Docker Compose (Neo4j, Qdrant, Redis, FastAPI, Celery worker, Streamlit) instead of Codespaces.
  - Reserve **Google Colab** only for the one GPU-bound step: DPO fine-tuning.

- **Stage 1 — Ingestion & cross-reference resolution:**
  - Define Pydantic schemas for Document (shared base), Clause, Sheet, Reference-edge, Correction, Eval-run — `node_id` prefixed by track (`clause_`/`sheet_`) to avoid cross-label collisions.
  - Write Neo4j constraints/migrations before any writes.
  - **Track A:** parse the 28,817 `.htm` MCC contracts deterministically (Unstructured.io HTML partitioner, or `BeautifulSoup`/`lxml`) — no VLM, since structure is already machine-readable. The 6 stray `application/pdf` rows in the same metadata are explicitly routed to Track B's path, not silently dropped. Follow with an LLM clause classifier (structured output) to label extracted text against the ~41 CUAD-style categories.
  - **Track B:** rasterize each PDF page to an image (PyMuPDF/pdf2image) first, then run a VLM (GPT-4o / Claude / Qwen2-VL) per page to extract dimensions, callouts, symbols, and cross-sheet references.
  - **Rule engine (`src/rules/`):** deterministic numeric checks (e.g. stair rise/run) against ICC-sourced thresholds — stores only the specific constants used, not bulk ICC text (copyrighted).
  - Resolve fuzzy/implicit references via Qdrant embedding search; resolve exact references via Neo4j graph lookup — same resolution logic, both tracks.
  - Build the first Inspect AI eval tasks: `clause_classification` (Track A, scored against CUAD v1 — CUAD's 41 questions are all *within-document* span extraction, so this is what its ~13,000 labels actually score), `reference_resolution` (Track A, scored against a gold set built from MCC metadata flags — see §7), `blueprint_extraction` (Track B, scored against manually spot-checked gold sheets — small, not a CI gate), and `rule_engine_checks` (hand-verified pass/fail cases).

- **Stage 2 — Agent reasoning:**
  - Build a LangGraph agent that traverses the graph, answers questions, and returns a structured citation trail — same agent pattern for both tracks, routed to the right node type.
  - Add an Inspect AI scorer for citation faithfulness, not just answer correctness.

- **Stage 3 — Human correction capture:**
  - Minimal Streamlit review UI where a reviewer approves or corrects an agent answer + citations, for either track.
  - Log corrections in a structured schema, auto-tagged by `track` (contracts/blueprint) and `failure_category` (extraction / resolution / reasoning).

- **Stage 4 — Closed-loop learning (Track A only; Track B stops at ingestion + eval):**
  - **Fact propagation (no training):** on correction, update the graph node and re-run any other case that touched it, via a Redis/Celery worker.
  - **DPO fine-tuning (Colab, GPU):** export Track A corrections as preference pairs `(prompt, chosen = corrected reasoning trace, rejected = agent's original trace)`, fine-tune a LoRA adapter with TRL, log to W&B, pull the adapter back. Frame this as the *mechanism demonstrated end-to-end*, not a proven improvement — real correction volume is small, so document a synthetic-correction bootstrap explicitly rather than implying the raw numbers show learning.
  - Regression-eval every past corrected case before promoting a new adapter; shadow-mode test against production before switching over.
  - **Serve base + DPO-adapted model side by side with vLLM**, and run a before/after comparison on held-out corrected cases — this is the actual demonstrable proof that DPO changed behavior, not just a training-loss curve.

- **Throughout:**
  - Every write goes through a repository layer (never raw Cypher/Qdrant calls scattered in business logic).
  - Every dataset and eval run is versioned and tagged with git commit + dataset version.
  - Inspect AI evals run in CI, not just manually.
  - Build Track A end-to-end first; only start Track B once Track A's pipeline and eval harness are proven, then reuse the same infrastructure.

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
│   ├── raw/                          # untouched source docs, DVC-tracked
│   │   ├── mcc_slice/                 # Track A: metadata.csv + documents/{cik}/{accession}/*.htm (+6 PDF rows, routed to Track B path)
│   │   ├── cuad_v1/                   # Track A eval gold: CUADv1.json, test.json
│   │   └── blueprint_samples/         # Track B: plans/{planset_id}/*.PDF (Medeek) — NOT YET PULLED
│   ├── processed/                    # extracted JSON, versioned, per track
│   └── schemas/                      # JSON Schema / Pydantic models for every data object — src/schemas/*.py is the source, this holds exported JSON Schema
├── src/
│   ├── schemas/                      # Pydantic models: Document (base), Clause, Sheet, ReferenceEdge, Correction, EvalRun
│   ├── ingestion/                    # Stage 1
│   │   ├── extract_html.py            # Track A — deterministic HTML parsing (28,817 rows)
│   │   ├── extract_blueprint.py       # Track B — PDF rasterization (PyMuPDF/pdf2image) → VLM extraction per page image; also handles the 6 Track A PDF rows
│   │   ├── resolve.py                 # shared — fuzzy (Qdrant) + exact (Neo4j) resolution
│   │   ├── graph_repo.py              # shared write layer — Neo4j only (Cypher lives here, nowhere else)
│   │   └── vector_repo.py             # shared write layer — Qdrant only (embeddings/collections)
│   ├── rules/                        # deterministic rule engine — numeric code checks (e.g. stair rise/run against ICC text), Track B only for now
│   ├── agent/                        # Stage 2 (LangGraph) — shared, routes by node type
│   ├── review/                       # Stage 3 (Streamlit) — shared UI, both tracks
│   ├── training/                     # Stage 4B (DPO scripts, run on Colab) — shared, tag by track
│   └── propagation/                  # Stage 4A worker — shared
├── evals/
│   ├── tasks/                        # Inspect AI Task definitions
│   │   ├── clause_classification.py   # Track A, scored against CUAD v1 (~13,000 within-document span labels)
│   │   ├── reference_resolution.py    # Track A, scored against a gold set derived from MCC amend/restate flags
│   │   ├── blueprint_extraction.py    # Track B, scored against a small manually spot-checked gold set
│   │   └── rule_engine_checks.py      # deterministic code-compliance checks, scored against hand-verified pass/fail cases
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
| **Document node** | `doc_id, doc_type, track(contracts/blueprint), source_filename, ingestion_timestamp, version, checksum(sha256), page_count(nullable — HTML has no page system; required on the VLM path), ocr_confidence(nullable — no OCR runs on HTML; populated on the VLM path only), extraction_method` — both nullable fields key off `extraction_method`, **not** `track`: the 6 `application/pdf` rows are `track=contracts` with `extraction_method=vlm` and so do carry page_count/ocr_confidence. |
| **Clause node** (Track A) | `node_id(prefixed "clause_"), doc_id, char_start, char_end, section_heading, dom_path, text, extracted_at, extractor_model_version, confidence_score, is_superseded, superseded_by, superseded_at` — no `bbox`/`page_number`: MCC contracts are styled HTML with no coordinate system, those fields would be permanently dead. `char_start`/`char_end` + `dom_path` are the real anchor the citation-faithfulness scorer needs. |
| **Sheet node** (Track B) | `node_id(prefixed "sheet_"), doc_id, sheet_type(floorplan/framing/elevation/electrical/...), planset_id, extracted_at, extractor_model_version(VLM), confidence_score, dimensions{}, callouts[]` |
| **Reference edge** | `source_node_id, target_node_id, reference_type(cites/supersedes/amends/references_detail), resolution_method(exact/fuzzy), resolution_confidence, resolved_at, resolver_model_version` |
| **Correction record** | `case_id, track, question, agent_answer, agent_citations, corrected_answer, corrected_citations, agent_reasoning_trace(nullable), corrected_reasoning_trace(nullable), failure_category, reviewer_id, corrected_at, graph_snapshot_id` — the two **trace** fields exist because §10 builds DPO pairs as `(prompt, chosen = corrected reasoning trace, rejected = agent's original trace)`; storing only the *answers* would leave Stage 4B with no chosen/rejected pair to export. Nullable because a reviewer fixing only a citation need not rewrite a trace, so the exporter filters on both being present. A correction whose output is identical to the agent's is rejected outright — that is an approval, and it would yield a degenerate pair where chosen == rejected. |
| **Eval run** | `run_id, track, model_version, adapter_version, dataset_version, git_commit_sha, timestamp, metrics{}` |

`node_id` is prefixed by track (`clause_...` / `sheet_...`) rather than relying on separate per-label uniqueness constraints — per-label `IS UNIQUE` constraints in Neo4j only guarantee uniqueness *within* that label, so an unprefixed id could collide across `Clause` and `Sheet` if reference edges ever resolve by raw `node_id` across tracks. Prefixing closes that gap cheaply.

A **citation** is itself a structured object, not a string: `{node_id, quoted_text, char_start?, char_end?}`. Stage 2's scorer checks citation *faithfulness*, which means verifying the quoted text actually appears at that offset in that node — a free-text citation cannot be checked mechanically, so the scorer would have nothing to score.

Every record carries provenance metadata (who/what produced it, when, with what model version). Write these as `src/schemas/*.py` before any Stage 1 code — `Document` is the shared base; `Clause` and `Sheet` both reference it.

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

# Track A — present now
dvc add data/raw/mcc_slice data/raw/cuad_v1
dvc add data/processed evals/datasets

# Track B — run this ONLY after the plansets are downloaded; `dvc add` on a
# missing path is a hard error, so it cannot be part of the initial run.
# dvc add data/raw/blueprint_samples

# Track every .dvc pointer that the commands above created. Note evals/datasets.dvc
# lands at the repo root, not under data/, so a data/-only glob would miss it.
git add data/raw/*.dvc data/processed.dvc evals/datasets.dvc .gitignore
git commit -m "version raw data: MCC slice, CUAD v1"
```
Ties every eval run and training run to a specific dataset version (`eval_run.dataset_version` in the schema references this).

**Do not hand-write `data/raw/` into `.gitignore`.** `dvc add` writes its own narrow rules (it appends `/mcc_slice` to `data/raw/.gitignore`), which ignore the *contents* while leaving the `.dvc` pointer files visible to git. A blanket `data/raw/` rule ignores the pointers too, and `git add data/raw/*.dvc` then fails with "paths are ignored by one of your .gitignore files" — the pointers are the one thing git must track.

**Note:** Medeek plansets are copyrighted sample drawings, free to view/use for a portfolio project but not for public redistribution — keep `blueprint_samples` on a private DVC remote, not pushed to public repo files.

---

## 5. Neo4j schema migrations

Don't create nodes ad hoc from Python — write explicit constraint/index migrations:

```cypher
-- infra/neo4j/001_init.cypher
-- node_id is prefixed by track ("clause_...", "sheet_...") at write time in graph_repo.py —
-- per-label constraints below only guarantee uniqueness WITHIN a label; the prefix convention
-- is what prevents a collision if reference edges ever resolve node_id across labels.
CREATE CONSTRAINT node_id_unique IF NOT EXISTS FOR (n:Clause) REQUIRE n.node_id IS UNIQUE;
CREATE INDEX doc_id_idx IF NOT EXISTS FOR (n:Clause) ON (n.doc_id);

CREATE CONSTRAINT sheet_id_unique IF NOT EXISTS FOR (n:Sheet) REQUIRE n.node_id IS UNIQUE;
CREATE INDEX sheet_planset_idx IF NOT EXISTS FOR (n:Sheet) ON (n.planset_id);
```
Run on container startup via a small init script. Schema-as-code, not implicit.

---

## 6. Stage 1 — Ingestion

**Track A (contracts) — deterministic, no VLM, with one explicit exception:**
- `src/ingestion/extract_html.py` — parse the 28,817 `text/html` MCC rows with Unstructured.io's HTML partitioner (or `BeautifulSoup`/`lxml`). Structure is already machine-readable; a VLM call here would be slower, costlier, and less accurate than direct parsing.
- The **6 `application/pdf` rows** in `metadata.csv` are not HTML and do not go through this parser — route them to `extract_blueprint.py` instead, and log the routing decision (`doc_type: application/pdf → routed to VLM path`) so it's an auditable choice, not a silent drop.
- Follow with an LLM clause classifier (structured output via `instructor`/Pydantic) to label extracted paragraphs against the ~41 CUAD-style clause categories — this is the genuinely learned step, not the parsing.

**Track B (blueprints) — VLM required, plus a rasterization pre-step:**
- `src/ingestion/extract_blueprint.py`:
  1. **Rasterize** each PDF page to an image first (`PyMuPDF`/`fitz` or `pdf2image` — add as an explicit dependency; VLMs take images, not raw PDF bytes).
  2. Call a VLM (GPT-4o / Claude / Qwen2-VL) on each page image to extract dimensions, symbols, and callout text as structured JSON.
- Also handles the 6 misrouted PDF rows from Track A above.

**Shared:**
- `src/ingestion/resolve.py` — fuzzy resolution via Qdrant embedding search (vague/implicit references), exact resolution via Neo4j graph lookup (explicit IDs/citations). Same logic serves both tracks.
- Structured JSON logging (`logging.yaml`) — not print statements.
- Write to the datastores only through a repository layer — never raw Cypher or Qdrant calls scattered through business logic. **One repository per backend**, since these are not the same kind of store and should not share a module:
  - `src/ingestion/graph_repo.py` — Neo4j. The only file in the project containing runtime Cypher (`MERGE`/`MATCH`). Takes and returns Pydantic models from `src/schemas`, not dicts, so it can assume the data is already valid. Use `MERGE` not `CREATE` so re-ingestion is idempotent, and parameterized queries (`$node_id`) not f-strings — a contract containing a stray quote would break an interpolated query, and Neo4j caches plans per parameterized statement.
  - `src/ingestion/vector_repo.py` — Qdrant. Collection setup, upserts, and similarity search. Qdrant is not a graph; it takes embedding vectors, so sharing a module with Cypher writes only obscures both.
  - Both are reused by the propagation worker (Stage 4A) rather than reimplemented — which is the main reason the layer exists at all.

---

## 6b. Rule engine — deterministic checks (give it a home, don't leave it implied)

The comparison table promises "deterministic numeric code checks (e.g. stair rise/run)" — that needs an actual owner or it's a promise the repo doesn't keep.

- `src/rules/` — plain Python functions checking extracted `Sheet` dimensions against numeric thresholds (e.g. stair rise ≤ 7.75", tread depth ≥ 10"), not an LLM call. Source the thresholds from ICC I-Code text.
- `evals/tasks/rule_engine_checks.py` — Inspect AI task scoring these functions against a small set of hand-verified pass/fail cases (you determine the correct answer manually, then check the function agrees).
- **ICC I-Codes are copyrighted**, more restrictively than the Medeek drawings — free to read on codes.iccsafe.org, not free to redistribute. Store only the specific numeric thresholds you actually use (as constants in `src/rules/`, with a comment citing the section), not bulk copies of the code text, in `data/raw/`.

---

## 7. Inspect AI eval harness (set up early, not last)

```bash
pip install inspect-ai
```
- `evals/tasks/clause_classification.py` — Track A, run against the DVC-versioned CUAD v1 gold set. **CUAD scores clause classification, not reference resolution:** all 41 of its questions are within-document span extraction ("Document Name", "Parties", "Agreement Date", ...), with answers shaped `{"text", "answer_start"}`. It contains no cross-document reference annotations at all — a keyword scan of the full question set for `amend`/`supersed`/`refer`/`exhibit`/`incorporat`/`attach` returns nothing. Its `answer_start` is a character offset, which is exactly why `Clause` anchors on `char_start`/`char_end`: the gold set is directly scoreable against our nodes.
- `evals/tasks/reference_resolution.py` — Track A, run against a gold set we build ourselves, because no public benchmark covers this task. `metadata.csv` carries the raw material: **7,428 rows flagged `amend`, 4,368 `restate`, 150 `termination`, 10 `joinder`**, and **2,399 of 5,285 CIKs have both an amendment and a candidate base agreement**. Match on `cik` + `parties`, hand-verify a few hundred pairs, and that is real supersedes/amends ground truth. Building the eval set is itself a stronger portfolio story than reusing a benchmark that does not fit.
- `evals/tasks/rule_engine_checks.py` — deterministic numeric code checks (§6b), scored against hand-verified pass/fail cases. Non-GPU and fast, so it belongs in the CI suite.
- `evals/tasks/blueprint_extraction.py` — Track B, run against a small manually spot-checked gold set (pick a few Medeek sheets, hand-verify dimensions/callouts).
- Log results with `run_id` + `track` + `git_commit_sha` + `dataset_version` attached.
- Wire into a GitHub Action so eval runs automatically on every PR touching `src/ingestion/` — eval as a CI gate, not a manual notebook check.

---

## 8. Stage 2 (agent) & Stage 3 (review UI)

- Agent: `src/agent/graph.py` (LangGraph), tools call `graph_repo.py` (graph traversal) and `vector_repo.py` (semantic lookup) — never the drivers directly.
- Review UI: `src/review/app.py` (Streamlit), writes through `src/review/correction_repo.py`.

---

## 9. Stage 4A — Propagation worker

Celery worker consuming from Redis, triggered on correction submission, re-queries affected cases via Cypher, re-runs the agent, updates records. Test with a synthetic correction first.

---

## 10. Stage 4B — DPO training on Colab

**Frame this honestly, in the repo and out loud:** this stage demonstrates the *closed-loop mechanism* — export → train → regression-eval → gated promotion, fully wired and reproducible — not a claimed accuracy improvement. Real correction volume from a single reviewer clicking through Streamlit will be dozens of examples, not thousands; DPO on ~50 pairs is noise, not learning, and shouldn't be presented as "the model got better." Document a synthetic-correction bootstrap (deliberately perturb some agent answers, have a stronger LLM or you play reviewer) to reach a volume where the loop is at least exercised end-to-end, and say so explicitly rather than implying the small real sample proves improvement.

**Track asymmetry is expected, not a flaw to hide:** Track A has CUAD's ~13,000 expert labels backing its eval; Track B's eval is a handful of manually spot-checked sheets — too small to gate CI or reliably detect regression. Given that, **Track B can stay deliberately thin: extraction + eval only, no DPO.** The contrast between tracks (deterministic parsing vs. VLM, and Track A's full loop vs. Track B's ingestion-only scope) is itself the demonstration of judgment — don't force symmetry that the eval data doesn't support.

DPO fine-tunes the **agent's reasoning model only** — extraction (Track A's HTML parser, Track B's VLM) stays frozen. If you do run DPO, source corrections from Track A (where you have real eval backing to check against via regression-eval), tagged by track in the export so scope is explicit either way.

```bash
# Locally
python src/training/export_dpo_dataset.py --out data/processed/dpo_pairs_v1.jsonl --track contracts
dvc add data/processed/dpo_pairs_v1.jsonl && git commit -m "dpo dataset v1 (contracts track, includes synthetic bootstrap — see README note on volume)"
```
Push to the DVC remote. In `notebooks/colab_dpo_training.ipynb`, pull that exact versioned file, run TRL `DPOTrainer` with LoRA, log to W&B, push the adapter to a private HF Hub repo (or back to DVC) tagged with the dataset version and track it came from.

---

## 11. Regression + shadow-mode eval

Back on your local machine: pull the adapter, point `agent_solver` at it (temporary vLLM endpoint on Colab/RunPod, or CPU for a small quantized test). Run `regression_eval` and shadow-mode comparison through Inspect AI, gate promotion on results.

---

## 11b. Serve the DPO adapter with vLLM — the actual "DPO in action" demo

This is the step that makes DPO *visible*, not just a training log. Without this, the adapter is just a file — this is what proves it changed behavior.

**Serve base and adapter from ONE server.** vLLM's `--enable-lora` exposes both through a single endpoint, selected per-request by the `model` field:

```bash
vllm serve <base-model-id> \
  --enable-lora \
  --lora-modules dpo-v1=./adapters/dpo_pairs_v1 \
  --port 8001
```
Then query `model="<base-model-id>"` for the base and `model="dpo-v1"` for the adapted version, same port.

Do **not** run two `vllm serve` processes for this. Each loads its own full copy of the base weights (~15 GB for a 7B in fp16), so two servers need ~30 GB — more than a Colab T4 (16 GB) or L4 (24 GB) has, and it will OOM. One server holds one copy of the base plus a LoRA adapter that is megabytes. Cheaper, fits the GPU you actually have, and it is the way vLLM is designed to serve adapters.

**Build a small before/after script** (`src/training/demo_before_after.py`):
- Take 5–10 held-out cases from the regression-eval set where the *base* model got it wrong and the *corrected* answer is known.
- Query the same endpoint twice with the same question, switching only the `model` field (base vs `dpo-v1`).
- Print side by side: question → base answer + citations → adapted answer + citations → ground truth. This is the artifact that actually answers "did DPO do anything."

**Wire it into the FastAPI layer** so the agent can be pointed at either model via config (`AGENT_MODEL=<base-model-id>` vs `AGENT_MODEL=dpo-v1`, same endpoint) — lets you flip between base and fine-tuned in the same running system, not just in a standalone script, which is a stronger demo than a notebook comparison.

**What this proves, honestly:** on a small correction set, does the adapter fix the specific errors it was trained on (regression eval) without breaking things it got right before (no regression)? That's a real, defensible claim — "generally better" isn't, given the data volume. Keep the demo framed as the former.

---

## 12. CI

GitHub Actions: on push, run unit tests + Inspect eval suite (non-GPU tasks) + lint (`ruff`/`black`). Reproducible, versioned, gated, logged — the last piece that makes it read as industry-norm rather than a script collection.

---

## Stack summary

| Layer | Tool |
|---|---|
| Orchestration | LangGraph |
| Document extraction — Track A (contracts) | Unstructured.io HTML partitioner / `BeautifulSoup` (deterministic, no VLM) + LLM clause classifier |
| Document extraction — Track B (blueprints) | `PyMuPDF`/`pdf2image` (rasterize PDF→image) → VLM (GPT-4o / Claude / Qwen2-VL) |
| Rule engine | Plain Python (`src/rules/`), thresholds sourced from ICC I-Codes (constants only, not bulk text — copyrighted) |
| Graph storage | Neo4j |
| Vector storage | Qdrant |
| Queue | Redis + Celery |
| Fine-tuning | Hugging Face TRL (`DPOTrainer`, LoRA via `peft`) — Track A reasoning model only |
| Eval harness | Inspect AI |
| Experiment tracking | Weights & Biases |
| Serving | vLLM (base + LoRA adapter, dual endpoints for before/after) + FastAPI |
| Data versioning | DVC |
| Dev environment | Local machine, Docker Desktop (Docker Compose) |
| GPU compute | Google Colab |

## Data sources

| Track | Source | What it is | Access | Status |
|---|---|---|---|---|
| A — raw corpus | Material Contracts Corpus (Stanford) | Real SEC Exhibit 10 contracts, metadata + `.htm` (28,817 rows) + `.PDF` (6 rows) | mcc.law.stanford.edu, bulk download | ✅ downloaded, DVC-tracked |
| A — eval gold | CUAD v1 | 510 contracts, ~13,000 expert clause labels | github.com/The-Atticus-Project/cuad | ✅ downloaded, DVC-tracked |
| B — raw corpus | Medeek Design sample plansets | ~20 real architectural PDF sheets per planset | design.medeek.com/plansets/.../PDF/ (open directory listing) | ⬜ not yet downloaded |
| B — code text | ICC I-Codes | Free-to-read IBC/IRC/etc. text for rule-engine thresholds | codes.iccsafe.org | ⬜ not pulled — **copyrighted, do not bulk-store**; extract only the specific numeric constants used, cite the section, keep the source text off-repo |
