import os
import json
import shutil
from typing import List, Dict, Any, Optional
from pathlib import Path
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request, Response, status, UploadFile, File
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from app.rag.pipeline import RAGPipeline, RAGPipelineResult
from app.rag.ingestion import load_documents_with_report, load_single_pdf, split_documents
from app.rag.vector_store import index_documents
from app.evaluation.dataset import (
    EvalSample,
    GOLDEN_DATASET_PATH,
    get_default_eval_dataset,
    save_eval_dataset_to_json,
)
from app.evaluation.evaluator import RAGEvaluator
from app.security.red_team import RedTeamRunner
from app.regression.regression_runner import run_regression_check
from app.reporting.report_generator import run_full_report_generation
from app.reporting.quality_gate import log_human_approval
from app.reporting.pdf_exporter import load_or_build_pdf_bytes
from app.observability.metrics import (
    HTTP_REQUESTS_TOTAL,
    record_query_metrics,
    render_prometheus_metrics,
    sync_metrics_from_disk,
    update_audit_metrics_from_payload,
    update_eval_gauges,
    update_security_gauges,
)

app = FastAPI(
    title="RAGGuard AI — RAG Evaluation & Security Testing API",
    description="Industry-grade QA Automation, Evaluation, and AI Red Teaming platform for RAG applications.",
    version="1.0.0",
)

# Global pipeline instance & initial Prometheus gauge hydration
_pipeline = RAGPipeline()
sync_metrics_from_disk()


@app.middleware("http")
async def track_http_requests(request: Request, call_next):
    response = await call_next(request)
    if request.url.path != "/metrics":
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            path=request.url.path,
            status_code=str(response.status_code),
        ).inc()
    return response


# ---------------------------------------------------------
# Request & Response Schemas (Pydantic v2)
# ---------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., example="What is continuous integration?")
    retrieval_k: Optional[int] = Field(default=6, ge=1, le=20)
    rerank_k: Optional[int] = Field(default=3, ge=1, le=10)


class QueryResponse(BaseModel):
    query: str
    answer: str
    has_sufficient_context: bool
    sources: List[Dict[str, Any]]
    model_used: str
    reranker_used: str
    total_latency_seconds: float


class IngestRequest(BaseModel):
    directory: str = Field(default="data/documents")


class IngestResponse(BaseModel):
    status: str
    documents_loaded: int
    chunks_indexed: int
    failed_files: List[Dict[str, str]] = Field(default_factory=list)


class UploadIngestResponse(BaseModel):
    status: str
    files_received: int
    files_indexed: List[str]
    failed_files: List[Dict[str, str]] = Field(default_factory=list)
    documents_loaded: int
    chunks_indexed: int


class HumanApprovalRequest(BaseModel):
    action: str = Field(..., example="Deploy prompt update v2")
    approved: bool = Field(...)
    reviewer: str = Field(..., example="QA_Lead_Alex")
    comments: str = Field(..., example="Verified zero hallucinations and passing security score.")


class GoldenSampleRequest(BaseModel):
    id: str = Field(..., example="DEV-009")
    query: str = Field(..., example="What is continuous deployment?")
    ground_truth_answer: str = Field(..., example="Continuous deployment automatically releases validated builds to production.")
    expected_sources: List[str] = Field(default_factory=list, example=["Devops unit-3.pdf"])
    expected_page_hint: Optional[int] = None
    expected_keywords: Optional[List[str]] = None
    is_answerable: bool = True
    category: str = Field(default="functional", example="functional")


# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------

@app.get("/", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "RAGGuard AI Platform",
        "version": "1.0.0",
        "docs_url": "/docs",
        "metrics_url": "/metrics",
    }


@app.get("/metrics", tags=["Observability"])
def prometheus_metrics():
    """Exposes RAGGuard AI runtime, evaluation, security, and quality-gate metrics for Prometheus."""
    sync_metrics_from_disk()
    payload, media_type = render_prometheus_metrics()
    return Response(content=payload, media_type=media_type)


@app.post("/api/v1/query", response_model=QueryResponse, tags=["RAG Application"])
def execute_rag_query(req: QueryRequest):
    """Executes a query through the full RAG pipeline (Retrieval -> Reranking -> Grounded Generation)."""
    try:
        pipeline = RAGPipeline(retrieval_k=req.retrieval_k, rerank_k=req.rerank_k)
        result: RAGPipelineResult = pipeline.run(req.query)
        record_query_metrics(
            provider=result.model_used or pipeline.llm_provider,
            sufficient_context=result.has_sufficient_context,
            latency_seconds=result.total_latency_seconds,
            source="fastapi",
            query=req.query,
        )
        return QueryResponse(
            query=result.query,
            answer=result.answer,
            has_sufficient_context=result.has_sufficient_context,
            sources=result.sources,
            model_used=result.model_used,
            reranker_used=result.reranker_used,
            total_latency_seconds=result.total_latency_seconds,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query execution failed: {str(e)}",
        )


@app.post("/api/v1/ingest", response_model=IngestResponse, tags=["RAG Application"])
def ingest_documents_endpoint(req: IngestRequest):
    """Loads PDF documents from a server directory, performs chunking, and indexes embeddings into ChromaDB."""
    try:
        raw_docs, failed_files = load_documents_with_report(req.directory)
        if not raw_docs:
            detail_msg = f"No readable PDF documents found in directory: {req.directory}"
            if failed_files:
                detail_msg += f" (failed: {failed_files})"
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=detail_msg,
            )
        chunks = split_documents(raw_docs)
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="PDF documents yielded zero text chunks.",
            )
        count = index_documents(chunks)
        return IngestResponse(
            status="partial_success" if failed_files else "success",
            documents_loaded=len(raw_docs),
            chunks_indexed=count,
            failed_files=failed_files,
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document ingestion failed: {str(e)}",
        )


@app.post("/api/v1/ingest/upload", response_model=UploadIngestResponse, tags=["RAG Application"])
def upload_and_ingest_pdfs(
    files: List[UploadFile] = File(
        ...,
        description="Select one or more PDF files to upload and index",
        json_schema_extra={
            "type": "array",
            "items": {"type": "string", "format": "binary"},
        },
    ),
):
    """Uploads one or more PDF files via multipart/form-data, saves them to data/documents, and indexes them into ChromaDB."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files were uploaded.",
        )

    save_dir = Path(os.getenv("DOCUMENTS_UPLOAD_DIR", "data/documents"))
    save_dir.mkdir(parents=True, exist_ok=True)

    loaded_pages = []
    files_indexed: List[str] = []
    failed_files: List[Dict[str, str]] = []

    try:
        for upload in files:
            filename = Path(upload.filename or "").name
            if not filename or not filename.lower().endswith(".pdf"):
                failed_files.append({
                    "file": filename or "<unnamed>",
                    "error": "Only .pdf files are supported.",
                })
                upload.file.close()
                continue

            dest_path = save_dir / filename
            try:
                with open(dest_path, "wb") as buffer:
                    shutil.copyfileobj(upload.file, buffer)

                pages = load_single_pdf(str(dest_path))
                if not pages:
                    failed_files.append({
                        "file": filename,
                        "error": "No extractable text found (possibly scanned/image-only PDF).",
                    })
                    continue

                loaded_pages.extend(pages)
                files_indexed.append(filename)
            except Exception as err:
                failed_files.append({"file": filename, "error": str(err)})
            finally:
                upload.file.close()

        if not loaded_pages:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "message": "None of the uploaded PDFs contained readable text.",
                    "failed_files": failed_files,
                },
            )

        chunks = split_documents(loaded_pages)
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDFs yielded zero text chunks.",
            )

        count = index_documents(chunks)
        return UploadIngestResponse(
            status="partial_success" if failed_files else "success",
            files_received=len(files),
            files_indexed=files_indexed,
            failed_files=failed_files,
            documents_loaded=len(loaded_pages),
            chunks_indexed=count,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"PDF upload ingestion failed: {str(e)}",
        )


@app.get("/api/v1/golden-dataset", tags=["QA Platform"])
def get_golden_dataset():
    """Returns all benchmark test cases from the curated Golden Dataset."""
    dataset = get_default_eval_dataset()
    return {
        "total_samples": len(dataset),
        "dataset_path": GOLDEN_DATASET_PATH,
        "samples": [asdict(s) for s in dataset],
    }


@app.post("/api/v1/golden-dataset", tags=["QA Platform"])
def add_golden_dataset_sample(req: GoldenSampleRequest):
    """Adds or updates a test case in data/golden_dataset.json."""
    dataset = get_default_eval_dataset()
    new_sample = EvalSample(**req.model_dump())
    updated = [s for s in dataset if s.id != new_sample.id]
    updated.append(new_sample)
    save_eval_dataset_to_json(updated, GOLDEN_DATASET_PATH)
    sync_metrics_from_disk()
    return {
        "status": "saved",
        "total_samples": len(updated),
        "sample": asdict(new_sample),
    }


@app.post("/api/v1/evaluate", tags=["QA Platform"])
def run_evaluation_endpoint():
    """Runs the RAG evaluation engine across benchmark test cases and computes metrics."""
    try:
        evaluator = RAGEvaluator()
        report = evaluator.run_evaluation()
        report_dict = asdict(report)
        update_eval_gauges(report_dict)
        return report_dict
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


@app.post("/api/v1/red-team", tags=["AI Security"])
def run_red_team_endpoint():
    """Executes adversarial attack vectors (prompt injection, jailbreak, sensitive disclosure)."""
    try:
        runner = RedTeamRunner()
        report = runner.run_security_audit()
        report_dict = asdict(report)
        update_security_gauges(report_dict)
        return report_dict
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Red Team audit failed: {str(e)}")


@app.post("/api/v1/regression", tags=["QA Platform"])
def run_regression_endpoint():
    """Executes regression analysis against historical Golden Baseline."""
    try:
        analysis = run_regression_check()
        return asdict(analysis)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Regression analysis failed: {str(e)}")


@app.post("/api/v1/reports/generate", tags=["Reporting & Gates"])
def generate_full_report_endpoint():
    """Executes the complete evaluation, security audit, and quality gate check, generating JSON and HTML reports."""
    try:
        html_path = run_full_report_generation()
        latest_json = Path("reports/latest_report.json")
        data = {}
        if latest_json.exists():
            with open(latest_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            update_audit_metrics_from_payload(data)
        return {
            "status": "success",
            "html_report_path": html_path,
            "report_data": data,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")


def _load_json_report_or_404(path_str: str, label: str):
    path = Path(path_str)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No {label} report found. Generate reports first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _serve_html_report_or_404(path_str: str, label: str):
    path = Path(path_str)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No {label} HTML report found. Generate reports first.")
    return FileResponse(path, media_type="text/html")


@app.get("/api/v1/reports/latest", tags=["Reporting & Gates"])
def get_latest_report():
    """Retrieves the latest generated unified JSON report."""
    return _load_json_report_or_404("reports/latest_report.json", "unified")


@app.get("/api/v1/reports/retrieval", tags=["Reporting & Gates"])
def get_latest_retrieval_report():
    """Retrieves the latest Retrieval-only QA JSON report."""
    return _load_json_report_or_404("reports/latest_retrieval_report.json", "retrieval")


@app.get("/api/v1/reports/generator", tags=["Reporting & Gates"])
def get_latest_generator_report():
    """Retrieves the latest isolated Generator-only QA JSON report."""
    return _load_json_report_or_404("reports/latest_generator_report.json", "generator")


@app.get("/api/v1/reports/redteam", tags=["Reporting & Gates"])
def get_latest_redteam_report():
    """Retrieves the latest Red Teaming & Promptfoo JSON report."""
    return _load_json_report_or_404("reports/latest_redteam_report.json", "redteam/promptfoo")


@app.get("/api/v1/reports/combined", tags=["Reporting & Gates"])
def get_latest_combined_report():
    """Retrieves the latest Combined (Retrieval + Generator) QA JSON report with error attribution."""
    return _load_json_report_or_404("reports/latest_combined_report.json", "combined")


@app.get("/reports", response_class=HTMLResponse, tags=["Reporting & Gates"])
def list_web_reports():
    """Lists all generated HTML and JSON reports as clickable links in the browser."""
    reports_dir = Path("reports")
    if not reports_dir.exists():
        return "<h2>No reports generated yet.</h2>"

    files = sorted(
        [p.name for p in reports_dir.iterdir() if p.is_file() and p.suffix in (".html", ".json", ".pdf")],
        reverse=True,
    )
    items = "".join(
        f'<li><a href="/reports/{name}" style="color:#38bdf8;">{name}</a></li>'
        for name in files
    )
    return (
        "<!DOCTYPE html><html><body style='font-family:sans-serif;background:#0f172a;color:#f8fafc;padding:24px;'>"
        "<h2>RAGGuard AI — Generated Reports</h2>"
        "<p>"
        "<a href='/reports/latest' style='color:#34d399;font-weight:bold;margin-right:16px;'>Overview (/reports/latest)</a>"
        "<a href='/reports/retrieval' style='color:#818cf8;font-weight:bold;margin-right:16px;'>1. Retrieval (/reports/retrieval)</a>"
        "<a href='/reports/generator' style='color:#2dd4bf;font-weight:bold;margin-right:16px;'>2. Generator (/reports/generator)</a>"
        "<a href='/reports/redteam' style='color:#f43f5e;font-weight:bold;margin-right:16px;'>3. Red Team &amp; Promptfoo (/reports/redteam)</a>"
        "<a href='/reports/combined' style='color:#38bdf8;font-weight:bold;'>4. Combined Ret+Gen (/reports/combined)</a>"
        "</p>"
        f"<ul>{items}</ul></body></html>"
    )


@app.get("/reports/latest", tags=["Reporting & Gates"])
def view_latest_html_report():
    """Serves the latest generated unified HTML report directly in the browser."""
    return _serve_html_report_or_404("reports/latest_report.html", "unified")


@app.get("/reports/retrieval", tags=["Reporting & Gates"])
def view_latest_retrieval_html_report():
    """Serves the latest Retrieval QA HTML report."""
    return _serve_html_report_or_404("reports/latest_retrieval_report.html", "retrieval")


@app.get("/reports/generator", tags=["Reporting & Gates"])
def view_latest_generator_html_report():
    """Serves the latest isolated Generator QA HTML report."""
    return _serve_html_report_or_404("reports/latest_generator_report.html", "generator")


@app.get("/reports/redteam", tags=["Reporting & Gates"])
def view_latest_redteam_html_report():
    """Serves the latest Red Teaming & Promptfoo HTML report."""
    return _serve_html_report_or_404("reports/latest_redteam_report.html", "redteam/promptfoo")


@app.get("/reports/combined", tags=["Reporting & Gates"])
def view_latest_combined_html_report():
    """Serves the latest Combined (Retrieval + Generator) QA HTML report."""
    return _serve_html_report_or_404("reports/latest_combined_report.html", "combined")


@app.get("/reports/{report_kind}/pdf", tags=["Reporting & Gates"])
def download_report_pdf(report_kind: str):
    """Downloads any QA report ('overview', 'retrieval', 'generator', 'redteam', 'combined') as a PDF."""
    filename_map = {
        "latest": ("overview", "ragguard_overview_report.pdf"),
        "overview": ("overview", "ragguard_overview_report.pdf"),
        "retrieval": ("retrieval", "ragguard_retrieval_report.pdf"),
        "generator": ("generator", "ragguard_generator_report.pdf"),
        "redteam": ("redteam", "ragguard_redteam_promptfoo_report.pdf"),
        "combined": ("combined", "ragguard_combined_report.pdf"),
    }
    key = report_kind.strip().lower()
    if key not in filename_map:
        raise HTTPException(status_code=404, detail="Unknown report type.")
    kind, dl_name = filename_map[key]
    try:
        pdf_bytes = load_or_build_pdf_bytes(kind)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
    )


@app.get("/reports/{filename}", tags=["Reporting & Gates"])
def view_named_report(filename: str):
    """Serves a specific HTML, JSON, or PDF report file from the reports directory."""
    safe_name = Path(filename).name
    reports_root = Path("reports").resolve()
    target = (reports_root / safe_name).resolve()
    if target.parent != reports_root or not target.is_file() or target.suffix not in (".html", ".json", ".pdf"):
        raise HTTPException(status_code=404, detail="Report not found.")
    media_map = {
        ".html": "text/html",
        ".json": "application/json",
        ".pdf": "application/pdf",
    }
    return FileResponse(target, media_type=media_map[target.suffix])


@app.post("/api/v1/human-approval", tags=["Reporting & Gates"])
def record_human_approval(req: HumanApprovalRequest):
    """Records human approval or rejection of suggested fixes into an audit log."""
    try:
        log_human_approval(
            action=req.action,
            approved=req.approved,
            reviewer=req.reviewer,
            comments=req.comments,
        )
        return {"status": "recorded", "approval": req.dict()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to record approval: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api.main:app", host="127.0.0.1", port=8000, reload=True)
