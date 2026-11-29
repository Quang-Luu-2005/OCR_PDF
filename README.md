# Traditional Medicine RAG Chatbot + Scientific PDF OCR

Two tools that turn Vietnamese traditional-medicine books into a question-answering assistant:

1. **`ocr/`** converts scanned or digital PDFs into clean Markdown and Word files. It detects the PDF type automatically, fixes OCR errors, can translate English papers into scientific Vietnamese, and keeps images and equations in place.
2. **`chatbot/`** extracts structured records from that Markdown with an LLM, indexes them with `BAAI/bge-m3`, and answers questions through an embedding-based router over four knowledge buckets. It runs as a CLI and as a FastAPI web app.

> **Team project.** This repository is a fork of [`HuyTran28/23CLCT2_TraditionalMedicineChatbot`](https://github.com/HuyTran28/23CLCT2_TraditionalMedicineChatbot), built by a team of four for an NLP course. See [Team and contributions](#team-and-contributions) for who built what.

## Architecture

```mermaid
flowchart LR
    PDF["PDF book or paper"] --> Detect{"Scan or digital?"}
    Detect -->|scan| Marker["Marker / Surya OCR"]
    Detect -->|digital| PyMuPDF["PyMuPDF text + images"]
    Marker --> Clean["OCR cleanup, tables, LaTeX"]
    PyMuPDF --> Clean
    Clean --> Translate["Optional EN to VI<br/>scientific translation"]
    Translate --> Out["Markdown + Word<br/>(images and OMML equations in place)"]

    Out --> Raw["data/raw Markdown"]
    Raw --> Extract["LLM schema extraction<br/>(Pydantic schemas, Groq)"]
    Extract --> JSONL["data/processed JSONL"]
    JSONL --> Store["bge-m3 vector store<br/>herbs | diseases | remedies | emergency"]

    Q["User question (Vietnamese)"] --> Router["Embedding router<br/>cosine vs bucket descriptions"]
    Store --> Router
    Router --> Retrieve["Top-k retrieval in one bucket"]
    Retrieve --> LLM["Answer LLM<br/>Groq or self-hosted"]
    LLM --> App["CLI / FastAPI web app<br/>with source images"]
```

### OCR tool (`ocr/`)

| Step | What it does |
|---|---|
| Type detection | `--mode auto` decides between OCR for scans and direct parsing for digital PDFs |
| Scanned PDFs | Marker / Surya OCR, with optional deskew and contrast preprocessing |
| Digital PDFs | PyMuPDF text, image and table extraction. No Docker or GPU needed |
| Cleanup | Normalizes OCR artifacts, preserves scientific notation, rebuilds tables |
| Translation | English to scientific Vietnamese through any OpenAI-compatible API (Gemini by default). Chunks are checkpointed, so a re-run resumes where it stopped |
| Export | Markdown plus `.docx`, with images placed at the right block and LaTeX converted to native Word (OMML) equations |

### RAG chatbot (`chatbot/`)

| Component | File | Notes |
|---|---|---|
| Book-aware chunking + schema extraction | `modules/ingest_pipeline.py`, `schemas/medical_schemas.py` | One Pydantic schema per record type (plant, remedy, syndrome, emergency protocol) |
| Vector store | `modules/vector_store.py` | Disk backend, `BAAI/bge-m3` embeddings, one index per bucket (238 herbs, 198 diseases, 30 remedies, 110 emergency records) |
| Router | `modules/router_engine.py` | Picks a bucket by cosine similarity between the question and Vietnamese bucket descriptions, plus a small keyword bias. No LLM call and no translation |
| LLM backends | `modules/llm_provider.py`, `modules/remote_llm.py` | Groq, or a self-hosted model (Colab notebook or vLLM) behind a small HTTP API |
| Web app | `webapp.py` | `POST /api/query`, image serving and a minimal UI |

## Evaluation

The test set has 120 Vietnamese question–answer pairs (`chatbot/evaluation/datasets/test.csv`). It compares two systems:

- **Baseline:** a naive LlamaIndex RAG over the raw Markdown.
- **Proposed:** the routed, schema-structured store.

Both are scored with RAGAS on context recall, answer correctness, faithfulness and answer relevancy.

[`chatbot/evaluation/kaggle_rag_eval/`](chatbot/evaluation/kaggle_rag_eval/) re-runs both systems on one controlled protocol on Kaggle T4 x2:

- the same self-hosted judge (`Qwen2.5-14B-Instruct-AWQ` on vLLM) and the same token caps for both arms;
- a pinned commit with SHA-256-verified inputs;
- paired bootstrap 95% confidence intervals.

The 120 questions are split across four sharded jobs, then merged and checked.

### Results (re-run, November 2026)

All 120 questions, scored by both systems. The difference is proposed − baseline, paired by question, with a bootstrap 95% CI (10,000 resamples).

| Metric | Baseline | Proposed | Difference | 95% CI |
|---|---|---|---|---|
| Context recall | 0.528 | 0.398 | **−0.126** | [−0.220, −0.034] |
| Answer correctness | 0.557 | 0.454 | **−0.103** | [−0.156, −0.050] |
| Faithfulness | 0.631 | 0.591 | −0.050 | [−0.128, +0.025] |
| Answer relevancy | 0.617 | 0.473 | **−0.144** | [−0.211, −0.080] |

Under this protocol, the proposed pipeline scores **lower** than the naive baseline on context recall, answer correctness and answer relevancy, and the CI excludes zero for all three. Faithfulness is inconclusive. The earlier CSVs in `chatbot/evaluation/results/` point the same way, but they covered different question subsets (49 baseline rows, 64 proposed). They also capped the judge at 512 tokens for the baseline and 2048 for the proposed system. This re-run is the first like-for-like comparison, and it shows the gap is real.

Four metric cells (3 baseline faithfulness, 1 proposed context recall) are NaN because the judge returned unparseable JSON. Each metric is reported with its own n.

The merged CSVs, summary and run metadata are in [`chatbot/evaluation/results/kaggle_rerun_20261128/`](chatbot/evaluation/results/kaggle_rerun_20261128/).

## Quick start

The commands below are for Windows PowerShell. Run them from the repository root unless a command changes directory.

### OCR a PDF

```powershell
python -m pip install -r ocr/requirements.txt
Copy-Item ocr/.env.example ocr/.env   # set GEMINI_API_KEY to enable translation
cd ocr
python main.py --input input/your.pdf --output output --mode auto
python -m pytest -q tests            # 17 unit tests
```

Add `--no-translate-vi` to skip translation, or `--batch` to process every PDF in `ocr/input/`. Details: [ocr/README.md](ocr/README.md).

### Build the index and ask a question

```powershell
python -m pip install -r chatbot/requirements.txt
Copy-Item chatbot/.env.example chatbot/.env   # GROQ_API_KEY or LLM_API_BASE
cd chatbot
python main.py ingest --schema MedicinalPlant --index-type herbs --jsonl-out ../data/processed/herbs_all.jsonl --persist-dir vector_data --backend disk
python main.py query --persist-dir vector_data --backend disk --question "Cây dứa có tác dụng gì về tiêu hóa?"
```

The processed JSONL for all four buckets is already in `data/processed/`. The ingest commands for the other buckets and the web app setup are in [chatbot/README.md](chatbot/README.md) and [chatbot/docs/PIPELINE.md](chatbot/docs/PIPELINE.md).

## Repository layout

```text
ocr/                     PDF -> Markdown/Word tool (src/core, src/processing, src/export, tests/)
chatbot/
  modules/, schemas/     ingestion, vector store, router, LLM backends
  webapp.py, main.py     FastAPI app and CLI
  evaluation/            test set, baseline and proposed evaluators, results, Kaggle re-run harness
data/
  raw/                   Markdown corpus (four books)
  processed/             extracted JSONL records per bucket
```

PDFs, vector indexes, embeddings and local outputs are git-ignored. Never commit `.env` files.

## Team and contributions

Team: [@HuyTran28](https://github.com/HuyTran28), [@vn-thaouyen](https://github.com/vn-thaouyen), [@uzumakithu11](https://github.com/uzumakithu11) and [@Quang-Luu-2005](https://github.com/Quang-Luu-2005).

- **RAG core** (ingestion, vector store, router, web app): mainly @HuyTran28.
- **Evaluation scripts** (baseline and proposed): mainly @HuyTran28 and @vn-thaouyen.

**My contributions (@Quang-Luu-2005):**

- **OCR tool:**
  - digital-PDF path with PyMuPDF;
  - table extraction and OCR-artifact normalization;
  - image preprocessing (deskew, contrast, crop);
  - Vietnamese scientific translation with checkpointing;
  - Word export with in-place images and LaTeX to OMML equations;
  - unit tests for these.
- **Restructuring:** split the repository into two independent tools (`ocr/`, `chatbot/`).
- **Kaggle re-evaluation harness** (`chatbot/evaluation/kaggle_rag_eval/`):
  - self-hosted vLLM judge with a shim for the repository's LLM API;
  - pinned and hash-verified sources;
  - sharded jobs with merge checks;
  - paired bootstrap confidence intervals.

## License

MIT. See [LICENSE](LICENSE).
