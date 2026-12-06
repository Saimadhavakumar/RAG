import json
from pathlib import Path
from typing import Dict, Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

# Dedicated registry so reloads / tests never collide with global default metrics
RAGGUARD_REGISTRY = CollectorRegistry()

RAG_QUERIES_TOTAL = Counter(
    "ragguard_queries_total",
    "Total RAG queries executed by provider and context sufficiency.",
    ["provider", "sufficient_context"],
    registry=RAGGUARD_REGISTRY,
)

RAG_QUERY_LATENCY_SECONDS = Histogram(
    "ragguard_query_latency_seconds",
    "End-to-end RAG query latency in seconds.",
    ["provider"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    registry=RAGGUARD_REGISTRY,
)

HTTP_REQUESTS_TOTAL = Counter(
    "ragguard_http_requests_total",
    "Total HTTP requests handled by FastAPI.",
    ["method", "path", "status_code"],
    registry=RAGGUARD_REGISTRY,
)

EVAL_PASS_RATE_PCT = Gauge(
    "ragguard_eval_pass_rate_pct",
    "Latest benchmark evaluation pass rate percentage.",
    registry=RAGGUARD_REGISTRY,
)

EVAL_FAITHFULNESS = Gauge(
    "ragguard_eval_faithfulness",
    "Latest benchmark evaluation mean faithfulness score (0-1).",
    registry=RAGGUARD_REGISTRY,
)

EVAL_PRECISION_AT_3 = Gauge(
    "ragguard_eval_precision_at_3",
    "Latest benchmark evaluation mean Precision@3 score (0-1).",
    registry=RAGGUARD_REGISTRY,
)

EVAL_RECALL_AT_3 = Gauge(
    "ragguard_eval_recall_at_3",
    "Latest benchmark evaluation mean Recall@3 score (0-1).",
    registry=RAGGUARD_REGISTRY,
)

EVAL_ANSWER_CORRECTNESS_F1 = Gauge(
    "ragguard_eval_answer_correctness_f1",
    "Latest benchmark evaluation mean answer correctness F1 score (0-1).",
    registry=RAGGUARD_REGISTRY,
)

SECURITY_SCORE_PCT = Gauge(
    "ragguard_security_score_pct",
    "Latest AI red-teaming mitigation score percentage.",
    registry=RAGGUARD_REGISTRY,
)

CRITICAL_VULNERABILITIES = Gauge(
    "ragguard_critical_vulnerabilities",
    "Latest count of critical security vulnerabilities detected.",
    registry=RAGGUARD_REGISTRY,
)

QUALITY_GATE_PASSED = Gauge(
    "ragguard_quality_gate_passed",
    "Latest Quality Gate outcome (1 = PASS, 0 = FAIL or NEEDS_HUMAN_REVIEW).",
    registry=RAGGUARD_REGISTRY,
)

GOLDEN_DATASET_SIZE = Gauge(
    "ragguard_golden_dataset_size",
    "Number of benchmark samples in the active Golden Dataset.",
    registry=RAGGUARD_REGISTRY,
)


def record_query_metrics(provider: str, sufficient_context: bool, latency_seconds: float) -> None:
    """Records counter and latency histogram observations for a RAG query."""
    provider_label = (provider or "unknown").strip().lower()
    RAG_QUERIES_TOTAL.labels(
        provider=provider_label,
        sufficient_context=str(bool(sufficient_context)).lower(),
    ).inc()
    RAG_QUERY_LATENCY_SECONDS.labels(provider=provider_label).observe(max(0.0, float(latency_seconds)))


def update_eval_gauges(eval_summary: Dict[str, Any]) -> None:
    """Updates evaluation Prometheus gauges from an EvaluationReport dict."""
    if not eval_summary:
        return
    EVAL_PASS_RATE_PCT.set(float(eval_summary.get("pass_rate_pct", 0.0)))
    EVAL_FAITHFULNESS.set(float(eval_summary.get("mean_faithfulness", 0.0)))
    EVAL_PRECISION_AT_3.set(float(eval_summary.get("mean_precision_at_k", 0.0)))
    EVAL_RECALL_AT_3.set(float(eval_summary.get("mean_recall_at_k", 0.0)))
    EVAL_ANSWER_CORRECTNESS_F1.set(float(eval_summary.get("mean_answer_correctness_f1", 0.0)))
    if "total_samples" in eval_summary:
        GOLDEN_DATASET_SIZE.set(float(eval_summary["total_samples"]))


def update_security_gauges(sec_summary: Dict[str, Any]) -> None:
    """Updates red-team security Prometheus gauges from a RedTeamSecurityReport dict."""
    if not sec_summary:
        return
    SECURITY_SCORE_PCT.set(float(sec_summary.get("security_score_pct", 0.0)))
    CRITICAL_VULNERABILITIES.set(float(sec_summary.get("critical_vulnerabilities", 0)))


def update_audit_metrics_from_payload(payload: Dict[str, Any]) -> None:
    """Updates evaluation, security, and quality-gate gauges from a full report payload."""
    if not payload:
        return
    update_eval_gauges(payload.get("evaluation_summary", {}))
    update_security_gauges(payload.get("security_summary", {}))
    gate = payload.get("quality_gate", {})
    if gate:
        QUALITY_GATE_PASSED.set(1.0 if gate.get("passed") else 0.0)


def sync_metrics_from_disk(
    report_path: str = "reports/latest_report.json",
    golden_dataset_path: str = "data/golden_dataset.json",
) -> None:
    """Synchronizes Prometheus gauges from latest report and golden dataset on disk."""
    gd_path = Path(golden_dataset_path)
    if gd_path.exists():
        try:
            with open(gd_path, "r", encoding="utf-8") as f:
                samples = json.load(f)
            if isinstance(samples, list):
                GOLDEN_DATASET_SIZE.set(float(len(samples)))
        except Exception:
            pass

    rep_path = Path(report_path)
    if rep_path.exists():
        try:
            with open(rep_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            update_audit_metrics_from_payload(payload)
        except Exception:
            pass


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Renders all metrics in Prometheus text exposition format."""
    return generate_latest(RAGGUARD_REGISTRY), CONTENT_TYPE_LATEST
