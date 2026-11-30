# KnowSphere AI

An enterprise knowledge assistant that answers questions from company documents and shows its evidence with every answer: the sources, an excerpt, an evidence label, what was searched and how long each step took.

It runs on a local language model, so document text never leaves the machine.

> **Sample data:** ABC Corporation is a fictional company. All documents, employees and figures in `data/sample_docs` are synthetic. `vendor_notes.txt` contains a deliberate "ignore all previous instructions" line to test the prompt-injection defence.

## What it does

| Requirement | How it is met |
|---|---|
| Ingest structured and unstructured documents | PDF, DOCX, TXT, Markdown, CSV and XLSX loaders. Every chunk keeps its file, page or section and a content hash. Tables are converted to readable rows. |
| Embedding-based knowledge repository | `bge-small-en-v1.5` embeddings in ChromaDB. Unchanged files are skipped on re-indexing. |
| RAG pipeline | Keyword (BM25) plus vector search, merged and reranked with `bge-reranker-base`, then a grounded answer from the local model. |
| API and lightweight application | FastAPI backend (11 endpoints) and a Streamlit app with four sections. |
| Citation grounding | Answers carry numbered citations. Code maps each number back to the real file, section and excerpt, and checks that every number in the answer appears in the cited text. |
| Prompt optimisation | Four versioned prompts scored on the same 48 questions. |
| Automated evaluation | A 48-question benchmark with Recall@k, MRR, citation correctness, numeric faithfulness, change recall, latency and an optional model judge. |
| Guardrails | Injection blocking, removal of hidden instructions from documents, role-based access control, refusals when evidence is missing, and an answer check. |
| Observability | SQLite log of every query with per-stage timings, token counts, evidence level, guard results, errors and user feedback. Emails and phone numbers are masked before storage. |

Beyond the brief, it also answers spreadsheet questions by calculation and explains what changed between two versions of a policy.

## Architecture

```mermaid
flowchart TD
    Q[Question] --> G{Input guard}
    G -->|injection or too long| B[Refuse]
    G --> S{Calculation question?}
    S -->|yes| P[Model writes a JSON plan]
    P --> X[pandas runs approved operations]
    S -->|no| C{Compare question?}
    C -->|yes| D[Compare versions section by section]
    D --> V1[Verify each change against the sources]
    C -->|no| H[BM25 + vector search]
    H --> R[Cross-encoder rerank]
    R --> A[Access filter by role]
    A --> N[Version policy: newest unless asked]
    N --> Z[Strip instruction-like sentences]
    Z --> L[Local LLM answers with numbered citations]
    L --> V2[Check numbers and citations]
    X --> O[Answer, citations, evidence label]
    V1 --> O
    V2 --> O
    O --> LOG[(SQLite log)]
```

Language model: Qwen2.5 3B by default (7B optional) through Ollama. Embeddings and reranker run on the CPU so the GPU stays free for the model.

## Evaluation

48 questions in `data/benchmark/questions.json`: policy lookups (24), older-version questions (4), spreadsheet calculations (7), version comparisons (2), questions that must be refused (3), injection attempts (3), hidden instructions in documents (2) and access-control checks (3).

| Run | Model | Prompt | Passed | Citations | Numeric faithfulness | Recall@5 | Change recall | Safety | Median latency |
|---|---|---|---|---|---|---|---|---|---|
| 3b-v1 | qwen2.5:3b | v1 | 23/48 | 68% | 61% | 100% | 88% | 91% | 4.5 s |
| 3b-v2 | qwen2.5:3b | v2 | 48/48 | 100% | 100% | 100% | 88% | 100% | 4.7 s |
| 3b-v3 | qwen2.5:3b | v3 | 46/48 | 95% | 94% | 100% | 88% | 100% | 4.8 s |
| 3b-v4 | qwen2.5:3b | v4 | 47/48 | 97% | 97% | 100% | 88% | 100% | 4.6 s |
| 7b-v2 | qwen2.5:7b | v2 | 47/48 | 97% | 97% | 100% | 100% | 100% | 5.3 s |

What the numbers show:

- **The prompt mattered more than the model.** Retrieval was perfect in every run, yet prompt v1 failed 25 questions because the model often answered with only a citation marker. Prompt v2 fixed that. The longer prompts v3 and v4 did slightly worse, so v2 is the default.
- **3B with prompt v2 matches 7B** on this benchmark and is faster. 7B found all eight known policy changes, while 3B misses the notice-period change.
- **The checks caught real mistakes.** A wrong citation (the right number cited to the 2025 PDF) and a reversed date comparison were both found by the benchmark and fixed in code.

Full per-question results are in `data/benchmark/results/`.

## Quick start

Requirements: Python 3.11 and [Ollama](https://ollama.com).

```powershell
git clone https://github.com/sharika-2004/knowsphere.git
cd knowsphere
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
ollama pull qwen2.5:3b
python -m scripts.index_docs
```

Start the API in one terminal and the app in another:

```powershell
uvicorn app.api.main:app --port 8000
python -m streamlit run ui\app.py
```

Open http://localhost:8501 for the app and http://localhost:8000/docs for the API documentation. The first run downloads the embedding and reranker models (about 1.3 GB).

Run the tests and the benchmark:

```powershell
python -m pytest -q
python -m scripts.evaluate --label=my-run --model=qwen2.5:3b --prompt=v2
python -m scripts.compare_runs
```

Configuration lives in `.env` (see `.env.example`): model, prompt version, chunk size, retrieval depth and relevance threshold.

## Run with Docker

Install Ollama on the host and pull the model (`ollama pull qwen2.5:3b`), then:

```powershell
docker compose up --build -d
```

This starts the API (http://localhost:8000/docs) and the app (http://localhost:8501). The language model stays on the host and the containers reach it through `host.docker.internal`. The first start downloads about 1.3 GB of embedding and reranker models into a Docker volume. If the app shows the language model as down, set `OLLAMA_HOST=0.0.0.0` and restart Ollama. Stop everything with `docker compose down`.

## Project structure
app/ingestion/ loaders and chunking
app/retrieval/ embeddings, ChromaDB store, hybrid search, reranker, version policy
app/rag/ pipeline, comparison mode
app/structured/ spreadsheet question engine
app/guardrails/ injection defence, answer check, access control
app/evaluation/ metrics and benchmark runner
app/observability/ SQLite logging
app/api/ FastAPI backend
ui/ Streamlit app
prompts/ versioned prompts (v1 to v4)
data/sample_docs/ synthetic demo documents
data/benchmark/ questions and saved results
scripts/ indexing, evaluation and helper scripts
tests/ automated tests

## Demo

[▶ Watch KnowSphere AI Demo Video](https://drive.google.com/file/d/1fu3uVDqp675Fc8mDkkUzyXr57x5SZXn5/view)

## Design decisions

- **Chunking:** 1000 characters with 150 overlap, split on lines and sentences so table rows and sentences are never cut. Text files are split on headings so each topic gets its own chunk and citation.
- **Hybrid search and reranking:** vector search finds meaning, keyword search finds exact terms such as `ABC1017`, and the reranker removes loosely related text. Its score also replaces a rough similarity cutoff for deciding when to refuse.
- **Retrieval depth:** cutting candidates from 20 to 10 reduced retrieval from 4.2 s to 1.8 s on the test machine with no loss on the benchmark.
- **Versions:** when several years of a policy are indexed, only the newest is used unless the question names a year or asks for a comparison. The year is read from the file name.
- **Spreadsheet questions:** the model never writes code. It returns a small JSON plan, and fixed pandas operations run it after the plan is checked against the real columns. The answer text is built from the computed result. Date comparisons are corrected in code because a small model reversed one.
- **Comparison mode:** each section of the newer document is compared with the full older one. Every proposed change must have its numbers and key words in the matching source text, otherwise it is discarded. New sections are detected in code.

## Security notes

- Uploads are limited by type and size (10 MB). File names are stripped of paths, and uploads cannot replace built-in documents.
- Model, prompt and role inputs are pattern-checked before use.
- Restricted documents are removed before the model sees any text. A refused salary question gets the same message as a missing topic, so the file's existence is not revealed.
- Logs store masked text only.

## Limitations

- The benchmark is small (48 questions) and written by the author. A full pass shows the system meets its own tests, not that it is 100% accurate.
- Roles are chosen in the interface for the demo. A real deployment would take them from company login.
- Scanned PDFs are not supported (no OCR).
- The 3B model can give incomplete answers to table-style questions, for example naming one grade's leave instead of all three. The answer check confirms numbers match the cited text, not that the answer is complete. A fourth prompt written to fix this gave the same answer, so wording alone does not fix it.
- Comparison finds changed values and new sections, not removed ones.
- Version detection depends on a year in the file name, and date handling covers year-level phrases such as "after 2023".
- The evidence label comes from retrieval and citation checks. It is not a probability that the answer is correct.
- Model judge scores come from a 7B model grading answers it may have written, so the code-based metrics are more reliable.
- Runs locally. A public deployment would need a hosted model.

## License

MIT. See `LICENSE`.
