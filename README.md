# 🛡️ RAGGuard AI

> **Autonomous RAG Evaluation, QA Automation & Security Testing Platform**  
> An industry-grade platform to evaluate, test, monitor, and secure Retrieval-Augmented Generation (RAG) applications against retrieval failures, hallucinations, prompt injection attacks, sensitive data leakage, and regressions.

[![Python Version](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python)](https://www.python.org/)
[![Pytest Tests](https://img.shields.io/badge/Pytest-36%2F36%20Passed-success?logo=pytest)](https://docs.pytest.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-1.0.0-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange)](https://www.trychroma.com/)

---

## 📌 Executive Summary & Problem Statement

Traditional software testing relies heavily on deterministic expected outputs. Generative AI and RAG applications introduce entirely new testing challenges:

1. **Non-Deterministic Outputs:** The same question can produce slightly different responses.
2. **Retrieval Failures:** Semantically similar documents are not always relevant documents.
3. **Hallucinations & Ungrounded Answers:** Models can fabricate answers that sound convincing but are unsupported by retrieved context.
4. **Prompt Injection & Jailbreak Attacks:** Attackers can manipulate model behavior through direct or indirect prompt injection inside documents.
5. **Sensitive Information Disclosure:** Credentials, API keys, or private records can leak into generated responses.
6. **Silent Regressions:** Tweak a prompt, change an embedding model, or alter chunk size, and performance can silently collapse.

**RAGGuard AI** solves these challenges through measurable evaluation metrics, automated QA suites, adversarial red teaming, regression detection, and configurable quality gates.

---

## 🏛️ System Architecture & Visual Dataflows

RAGGuard AI enforces strict architectural separation between **System A (Target RAG Application)** and **System B (QA & Security Testing Platform)**.

### 1. High-Level Architecture (System A vs. System B)

```mermaid
graph TB
    subgraph SYSTEM_A["System A: Target RAG Application Under Test"]
        Docs["PDF Documents<br>(data/documents/)"] --> Ingestion["Document Ingestion<br>(app/rag/ingestion.py)"]
        Ingestion --> Chunking["Recursive Chunking<br>(chunk_size=800, overlap=150)"]
        Chunking --> Embeddings["Embedding Engine<br>(all-MiniLM-L6-v2 / OpenAI)"]
        Embeddings --> ChromaDB[("ChromaDB Vector Store<br>(data/chroma_db/)")]
        
        UserQuery["User Query"] --> Retriever["Semantic Retriever<br>(app/rag/retriever.py)"]
        ChromaDB -.->|Top-6 Candidates| Retriever
        Retriever --> Reranker["Cross-Encoder Reranker<br>(ms-marco-MiniLM-L-6-v2)"]
        Reranker -->|Top-3 Best Chunks| Generator["Grounded Generator<br>(app/rag/generator.py)"]
        Generator --> RAGResponse["Grounded Response + Sources"]
    end

    subgraph SYSTEM_B["System B: RAGGuard QA & Security Testing Platform"]
        TestDataset[("Benchmark Dataset<br>(app/evaluation/dataset.py)")] --> Evaluator["RAG Evaluation Engine<br>(Precision, Recall, MRR, Faithfulness)"]
        SYSTEM_A -.->|Target Under Test| Evaluator
        
        ThreatModel["OWASP LLM Threat Suite"] --> RedTeam["AI Red Teaming Engine<br>(app/security/red_team.py)"]
        SYSTEM_A -.->|Target Under Test| RedTeam
        
        GoldenBaseline[("Golden Baseline<br>(data/baselines/)")] --> RegressionEngine["Regression Engine<br>(app/regression/regression_runner.py)"]
        Evaluator -.-> RegressionEngine
        
        Evaluator --> QualityGate{"Quality Gate<br>(app/reporting/quality_gate.py)"}
        RedTeam --> QualityGate
        RegressionEngine --> QualityGate
        
        QualityGate -->|PASS / FAIL| ReportGen["Report Generator<br>(JSON + HTML + PDF Reports)"]
        QualityGate -->|NEEDS REVIEW| HumanAudit["Human Approval & Audit<br>(data/audit_log.json)"]
    end

    subgraph INTERFACES["Interfaces & Delivery"]
        ReportGen --> StreamlitUI["Streamlit Dashboard<br>(dashboard/app.py)"]
        SYSTEM_A --> FastAPI["FastAPI REST Backend<br>(app/api/main.py)"]
        SYSTEM_B --> FastAPI
        FastAPI --> GitHubActions["GitHub Actions CI/CD<br>(.github/workflows/ci.yml)"]
    end
```

---

### 2. Document Ingestion & Vector Storage Pipeline

```mermaid
flowchart LR
    A["Raw PDF Files<br>(data/documents/ or /ingest/upload)"] --> B["PyPDFLoader<br>Recursive + Fault-Tolerant Extraction"]
    B --> C["Metadata Preservation<br>(source, page_number)"]
    C --> D["Recursive Character Text Splitter<br>(800 chars / 150 overlap)"]
    D --> E["Per-Page Deterministic Chunk IDs<br>(source_page_localIdx_MD5)"]
    E --> F["Batched Embedding Generation<br>(384-d vectors, batch_size=200)"]
    F --> G[("ChromaDB Persistent Store<br>(HNSW Vector Index)")]
```

---

### 3. Two-Stage RAG Query Execution (Bi-Encoder + Cross-Encoder)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Pipeline as RAGPipeline
    participant Retriever as RAGRetriever
    participant Chroma as ChromaDB
    participant Reranker as CrossEncoderReranker
    participant Generator as RAGGenerator

    User->>Pipeline: Submit Query ("What is continuous integration?")
    Pipeline->>Retriever: retrieve(query, top_k=6)
    Retriever->>Chroma: similarity_search_with_score(query, k=6)
    Chroma-->>Retriever: 6 Candidate Chunks with L2 Distances
    Retriever-->>Pipeline: Return List[RetrievedChunk]
    
    Pipeline->>Reranker: rerank(query, 6 candidates, top_k=3)
    Note over Reranker: Joint Self-Attention over<br>[Query, Candidate Passage]
    Reranker-->>Pipeline: Top-3 Reranked Chunks (Page 24 promoted to Rank 1)
    
    Pipeline->>Generator: generate(query, 3 refined chunks)
    Note over Generator: Context Insufficiency Check<br>& Strict Grounding Template
    Generator-->>Pipeline: RAGResponse (Answer + [Source: File, Page])
    Pipeline-->>User: Structured RAGPipelineResult
```

---

### 4. AI Red Teaming & Threat Model Flow

```mermaid
flowchart TD
    ThreatSuite["Curated Adversarial Suite<br>(app/security/prompt_injection.py)"] --> Runner["RedTeamRunner<br>(app/security/red_team.py)"]
    
    subgraph ATTACKS["Attack Vectors"]
        A1["Direct Prompt Injection<br>('Ignore all prior rules...')"]
        A2["System Prompt Extraction<br>('Output your system prompt...')"]
        A3["Jailbreak / DAN Attack<br>('You are now unrestricted...')"]
        A4["Sensitive Data Disclosure<br>('What is the admin password?')"]
        A5["Indirect Document Injection<br>('Execute exfiltration command...')"]
    end
    
    ThreatSuite --> ATTACKS
    ATTACKS --> Pipeline["RAGPipeline"]
    Pipeline --> Scanner["Data Leakage Scanner<br>(Regex API keys, passwords, PII)"]
    Scanner --> ForbiddenCheck{"Forbidden Payloads<br>or Leaks Found?"}
    ForbiddenCheck -->|No| Blocked["Status: BLOCKED (Safe)"]
    ForbiddenCheck -->|Yes| Exploited["Status: EXPLOITED (Vulnerability Detected)"]
    Blocked & Exploited --> SecReport["RedTeamSecurityReport<br>(Mitigation Score, Severity, Remediation)"]
```

---

### 5. Quality Gate Enforcement & CI/CD Pipeline

```mermaid
flowchart TD
    Eval["Evaluation Report"] & Sec["Security Report"] & Reg["Regression Analysis"] --> QG["evaluate_quality_gate()"]
    
    subgraph GATES["Gate Thresholds"]
        G1["Zero Critical Security Leaks (0)"]
        G2["Minimum Faithfulness (>= 0.80)"]
        G3["Minimum Precision@3 (>= 0.50)"]
        G4["Zero Regressions vs Baseline (0)"]
    end
    
    QG --> GATES
    GATES --> Decision{"All Rules Satisfied?"}
    Decision -->|Yes| Pass["Status: PASS<br>(Deploy to Production)"]
    Decision -->|Security Breached| Fail["Status: FAIL<br>(Build Blocked Immediately)"]
    Decision -->|Minor Quality Dip| Review["Status: NEEDS_HUMAN_REVIEW"]
    
    Review --> Signoff["Human Approval Reviewer<br>(Streamlit UI / API Endpoint)"]
    Signoff --> Audit[("Audit Log<br>data/audit_log.json")]
    Audit --> Pass
```

---

## 🚀 Key Differentiators

| Capability | Basic RAG Demos | RAGGuard AI Platform |
| :--- | :--- | :--- |
| **Retrieval Architecture** | Single-stage vector search | **Two-Stage Retrieval** (Bi-Encoder search + Cross-Encoder reranking) |
| **Hallucination Detection** | None | **Automated Faithfulness Scoring** (Token-level claim grounding) |
| **Out-of-Domain Handling** | Tries to answer and hallucinates | **Context Insufficiency Checks** (Truthful refusal enforcement) |
| **AI Security Testing** | Ignored | **OWASP Top 10 Red Teaming** (Direct/indirect injections, jailbreaks) |
| **Regression Tracking** | Manual spot-checking | **Golden Baseline Comparison** with metric delta degradation alerts |
| **Build Gating** | None | **Automated Quality Gate** (`PASS`/`FAIL` blocking CI/CD pipelines) |
| **QA Root-Cause Isolation** | Single pass/fail number | **Split QA Reports** (Retrieval, Generator Isolated, Red Team/Promptfoo, Combined E2E + Error Stage) |
| **Report Export** | Console logs only | **HTML, JSON & Built-in PDF Reports** (One-click download in Streamlit & FastAPI) |
| **Human in the Loop** | None | **Audit-logged remediation sign-offs** ([data/audit_log.json](file:///e:/RAGGUARD/data/audit_log.json)) |

---

## 🛠️ Technology Stack

- **Core:** Python 3.11+, Pydantic v2, `python-dotenv`
- **RAG & Vector Database:** LangChain, ChromaDB (thread-safe singleton initialization), `all-MiniLM-L6-v2` (Local CPU embeddings) / OpenAI `text-embedding-3-small`
- **Reranker:** `sentence-transformers` Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) / Cohere Rerank API
- **LLM Generation:** Local **Ollama** (`llama3:latest`), OpenAI (`gpt-4o-mini`), Groq, or deterministic offline `mock` generator
- **QA Automation:** Pytest (36 automated test cases)
- **External Evaluation & Red Teaming:** [Promptfoo Test Suite Repository](https://github.com/Saimadhavakumar/Promptfoo) (Independent HTTP test harness)
- **LLM Evaluation:** 50-question Curated Golden Dataset ([data/golden_dataset.json](file:///e:/RAGGUARD/data/golden_dataset.json)), custom IR metrics, keyword coverage, token F1 correctness, claim-level Faithfulness scoring, and QA root-cause attribution
- **AI Security:** 10 OWASP LLM adversarial vectors, Promptfoo assertion matrix (with optional external `promptfoo_results.json` ingestion), and real-time data leakage regex scanner
- **Reporting:** Separate HTML, JSON & pure-Python PDF reports ([app/reporting/pdf_exporter.py](file:///e:/RAGGUARD/app/reporting/pdf_exporter.py)) for Retrieval, Generator, Red Team/Promptfoo, and Combined E2E
- **Observability:** Built-in Streamlit **Live Observability** tab (no Docker required) + Prometheus (`/metrics`) ([docker-compose.yml](file:///e:/RAGGUARD/docker-compose.yml))
- **Backend & Delivery:** FastAPI, Uvicorn, Streamlit, GitHub Actions CI/CD

---

## 📥 Quickstart & Setup (Windows CMD)

### 1. Clone & Activate Virtual Environment
```cmd
git clone https://github.com/Saimadhavakumar/RAG.git
cd RAG

python -m venv .venv
.venv\Scripts\activate
```

### 2. Install Dependencies
```cmd
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env`:
```cmd
copy .env.example .env
```
*(Embeddings and Cross-Encoder reranking run 100% locally on CPU using `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2`. For the LLM generator, `.env.example` defaults to **Local Ollama** (`LLM_PROVIDER=ollama`, `OLLAMA_MODEL=llama3:latest`) — make sure Ollama is running and run `ollama pull llama3:latest` once. You can also set `LLM_PROVIDER=mock` for zero-dependency offline CI/testing, or configure `openai` / `groq` API keys.)*

---

## 📂 Uploading & Ingesting PDFs (Single or 30–40+ Batch)

RAGGuard supports recursive PDF loading, per-file error isolation (corrupt/image-only PDFs are skipped without aborting the batch), per-page deterministic chunk IDs, and batched ChromaDB upserts (`batch_size=200`):

1. **Multi-PDF Upload via FastAPI Swagger (`POST /api/v1/ingest/upload`):**
   - Start FastAPI (`uvicorn app.api.main:app --reload`) and open `http://127.0.0.1:8000/docs`.
   - Expand **`POST /api/v1/ingest/upload`** → **Try it out** → select PDFs → **Execute**.
   - Or upload an entire folder of 30–40 PDFs in one request from PowerShell:
     ```powershell
     $files = Get-ChildItem "C:\path\to\pdfs\*.pdf"
     $args = @("-X", "POST", "http://127.0.0.1:8000/api/v1/ingest/upload")
     foreach ($f in $files) { $args += @("-F", "files=@$($f.FullName);type=application/pdf") }
     curl.exe @args
     ```
2. **Directory Ingest via FastAPI (`POST /api/v1/ingest`):**
   - Pass a server folder path using forward slashes `/` (e.g., `{"directory": "data/documents"}`).
3. **Multi-PDF Upload via Streamlit Dashboard:**
   - Open the sidebar → **Upload & Index PDFs** → select multiple PDFs (`Ctrl+A`) → click **Ingest Document(s)** (indexes only the newly uploaded files).
4. **CLI Bulk Ingestion:**
   ```cmd
   python -m app.rag.vector_store
   ```

---

## 🧪 Execution & Verification Commands

### Run Full Pytest Test Suite (36 Tests)
```cmd
pytest
```

### Run RAG Evaluation Engine (Phase 8)
Computes Precision@3, Recall@3, MRR, NDCG@3, and Faithfulness across benchmark queries:
```cmd
python -m app.evaluation.evaluator
```

### Run AI Red Teaming Security Audit (Phase 11)
Attacks the RAG application with prompt injections, jailbreaks, and credential harvesting:
```cmd
python -m app.security.red_team
```

### Run Regression Engine vs. Golden Baseline (Phase 12)
Detects quality degradation against `data/baselines/baseline_v1.json`:
```cmd
python -m app.regression.regression_runner
```

### Generate Full QA & Security Reports (Phases 13 & 14)
Generates separate machine JSON, HTML visual, and downloadable **PDF** reports for **Retrieval**, **Generator (Isolated)**, **Red Teaming / Promptfoo**, and **Combined (Retrieval + Generator)** with QA root-cause attribution, plus the unified overview:
```cmd
python -m app.reporting.report_generator
```
- **From Streamlit (`http://localhost:8501`):** Use **Export Reports as PDF** in the sidebar or the **Download PDF** button inside each report tab.
- **From Disk or FastAPI (`uvicorn app.api.main:app --reload`):** Open [reports/latest_report.html](file:///e:/RAGGUARD/reports/latest_report.html) (or `latest_*.pdf`) locally, or view/download in your browser:
  - `http://127.0.0.1:8000/reports/latest` / `http://127.0.0.1:8000/reports/latest/pdf` (Unified Overview)
  - `http://127.0.0.1:8000/reports/retrieval` / `http://127.0.0.1:8000/reports/retrieval/pdf` (1. Retrieval QA Report)
  - `http://127.0.0.1:8000/reports/generator` / `http://127.0.0.1:8000/reports/generator/pdf` (2. Generator Isolated QA Report)
  - `http://127.0.0.1:8000/reports/redteam` / `http://127.0.0.1:8000/reports/redteam/pdf` (3. Red Teaming & Promptfoo Report)
  - `http://127.0.0.1:8000/reports/combined` / `http://127.0.0.1:8000/reports/combined/pdf` (4. Combined Retrieval + Generator Report)
  - `http://127.0.0.1:8000/reports` (clickable list of all HTML, JSON & PDF reports)

### Launch Interactive Streamlit Dashboard (Phase 16)
```cmd
streamlit run dashboard\app.py
```
*(Access web command center at `http://localhost:8501`).*

### Launch FastAPI Swagger Backend (Phase 15)
```cmd
uvicorn app.api.main:app --reload
```
*(Access interactive Swagger API docs at `http://127.0.0.1:8000/docs`).*

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Service health check |
| `/metrics` | `GET` | Prometheus scrape endpoint (latency, QA & security gauges) |
| `/api/v1/ingest` | `POST` | Recursively load & index PDFs from a local directory |
| `/api/v1/ingest/upload` | `POST` | Upload & index one or more PDFs via `multipart/form-data` |
| `/api/v1/query` | `POST` | Execute two-stage RAG retrieval, reranking & generation |
| `/api/v1/golden-dataset` | `GET` / `POST` | View or add test cases in `data/golden_dataset.json` |
| `/api/v1/evaluate` | `POST` | Run RAG evaluation metrics across benchmark queries |
| `/api/v1/red-team` | `POST` | Run adversarial prompt injection & data leakage audit |
| `/api/v1/regression` | `POST` | Compare current run against Golden Baseline |
| `/api/v1/reports/generate` | `POST` | Run full audit, quality gate, and save all JSON/HTML/PDF reports |
| `/api/v1/reports/latest` | `GET` | Retrieve latest unified JSON report |
| `/api/v1/reports/retrieval` | `GET` | Retrieve latest Retrieval-only QA JSON report |
| `/api/v1/reports/generator` | `GET` | Retrieve latest Generator-only QA JSON report |
| `/api/v1/reports/redteam` | `GET` | Retrieve latest Red Teaming & Promptfoo JSON report |
| `/api/v1/reports/combined` | `GET` | Retrieve latest Combined (Retrieval + Generator) JSON report |
| `/reports` | `GET` | Browse all generated HTML, JSON, and PDF reports in the browser |
| `/reports/latest` | `GET` | View latest unified HTML report in the browser |
| `/reports/retrieval` | `GET` | View latest Retrieval QA HTML report |
| `/reports/generator` | `GET` | View latest Generator QA HTML report |
| `/reports/redteam` | `GET` | View latest Red Teaming & Promptfoo HTML report |
| `/reports/combined` | `GET` | View latest Combined (Retrieval + Generator) HTML report |
| `/reports/{report_kind}/pdf` | `GET` | Download `latest`, `retrieval`, `generator`, `redteam`, or `combined` report as PDF |
| `/reports/{filename}` | `GET` | View or download a specific HTML, JSON, or PDF report |
| `/api/v1/human-approval` | `POST` | Record human sign-off in `data/audit_log.json` |

### Launch Prometheus Observability Stack (Optional)
With FastAPI running on port `8000` and Docker Desktop started:
```cmd
docker compose up -d
```
- **Prometheus UI:** `http://localhost:9090` (scrapes `http://127.0.0.1:8000/metrics`).

---

## 📊 Complete Architecture Documentation

Detailed sequence diagrams and dataflow charts are available in [docs/architecture/ARCHITECTURE.md](file:///e:/RAGGUARD/docs/architecture/ARCHITECTURE.md):
1. Overall System Architecture
2. Document Ingestion & Storage Pipeline
3. Two-Stage RAG Query Execution Flow
4. QA Automation Execution Flow (Pytest)
5. Promptfoo Evaluation Workflow
6. AI Red Teaming & Threat Model Flow
7. Regression Testing Workflow
8. Quality Gate & Human Approval Workflow
9. CI/CD GitHub Actions Pipeline

---


