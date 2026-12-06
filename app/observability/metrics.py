import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    from prometheus_client import (
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
        CONTENT_TYPE_LATEST,
    )
    _HAS_PROMETHEUS = True
except ImportError:
    _HAS_PROMETHEUS = False
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"

    class CollectorRegistry:  # type: ignore[no-redef]
        def __init__(self):
            self._metrics: List[Any] = []

        def register(self, metric: Any) -> None:
            self._metrics.append(metric)

    class _FallbackMetric:
        _metric_type = "gauge"

        def __init__(self, name: str, documentation: str, labelnames=(), registry=None, **_kwargs):
            self.name = name
            self.documentation = documentation
            self.labelnames = list(labelnames) if labelnames else []
            self._values: Dict[tuple, float] = {}
            self._counts: Dict[tuple, int] = {}
            if registry is not None and hasattr(registry, "register"):
                registry.register(self)

        class _Bound:
            def __init__(self, parent: "_FallbackMetric", key: tuple):
                self._parent = parent
                self._key = key

            def inc(self, amount: float = 1.0) -> None:
                self._parent._values[self._key] = self._parent._values.get(self._key, 0.0) + float(amount)

            def set(self, value: float) -> None:
                self._parent._values[self._key] = float(value)

            def observe(self, value: float) -> None:
                self._parent._values[self._key] = self._parent._values.get(self._key, 0.0) + float(value)
                self._parent._counts[self._key] = self._parent._counts.get(self._key, 0) + 1

        def labels(self, *args, **kwargs):
            if args:
                key = tuple(str(a) for a in args)
            else:
                key = tuple(str(kwargs.get(lbl, "")) for lbl in self.labelnames)
            return self._Bound(self, key)

        def inc(self, amount: float = 1.0) -> None:
            self._values[()] = self._values.get((), 0.0) + float(amount)

        def set(self, value: float) -> None:
            self._values[()] = float(value)

        def observe(self, value: float) -> None:
            self._values[()] = self._values.get((), 0.0) + float(value)
            self._counts[()] = self._counts.get((), 0) + 1

        def render_lines(self) -> List[str]:
            lines = [
                f"# HELP {self.name} {self.documentation}",
                f"# TYPE {self.name} {self._metric_type}",
            ]
            items = self._values.items() if self._values else ([ ((), 0.0) ] if not self.labelnames else [])
            for key, val in items:
                lbl_str = ""
                if self.labelnames and key:
                    pairs = [f'{k}="{v}"' for k, v in zip(self.labelnames, key)]
                    lbl_str = "{" + ",".join(pairs) + "}"
                if self._metric_type == "histogram":
                    cnt = self._counts.get(key, 0)
                    lines.append(f"{self.name}_sum{lbl_str} {val}")
                    lines.append(f"{self.name}_count{lbl_str} {cnt}")
                else:
                    lines.append(f"{self.name}{lbl_str} {val}")
            return lines

    class Counter(_FallbackMetric):  # type: ignore[no-redef]
        _metric_type = "counter"

    class Gauge(_FallbackMetric):  # type: ignore[no-redef]
        _metric_type = "gauge"

    class Histogram(_FallbackMetric):  # type: ignore[no-redef]
        _metric_type = "histogram"

    def generate_latest(registry):  # type: ignore[misc]
        lines: List[str] = []
        for metric in getattr(registry, "_metrics", []):
            lines.extend(metric.render_lines())
        return ("\n".join(lines) + "\n").encode("utf-8")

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


TELEMETRY_LOG_PATH = "data/telemetry_log.json"
_TELEMETRY_LOCK = threading.Lock()


def record_query_metrics(
    provider: str,
    sufficient_context: bool,
    latency_seconds: float,
    source: str = "api",
    query: str = "",
    faithfulness: Optional[float] = None,
    telemetry_path: str = TELEMETRY_LOG_PATH,
) -> None:
    """Records Prometheus counters/histograms and appends to the rolling local telemetry log."""
    provider_label = (provider or "unknown").strip().lower()
    RAG_QUERIES_TOTAL.labels(
        provider=provider_label,
        sufficient_context=str(bool(sufficient_context)).lower(),
    ).inc()
    RAG_QUERY_LATENCY_SECONDS.labels(provider=provider_label).observe(max(0.0, float(latency_seconds)))

    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "provider": provider_label,
        "sufficient_context": bool(sufficient_context),
        "latency_seconds": round(max(0.0, float(latency_seconds)), 3),
        "faithfulness": round(float(faithfulness), 4) if faithfulness is not None else None,
        "query_preview": (query or "")[:80],
    }
    path = Path(telemetry_path)
    with _TELEMETRY_LOCK:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            history: List[Dict[str, Any]] = []
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, list):
                    history = loaded
            history.append(entry)
            history = history[-200:]
            with open(path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
        except Exception:
            pass


def load_telemetry_log(telemetry_path: str = TELEMETRY_LOG_PATH) -> List[Dict[str, Any]]:
    """Loads persisted query telemetry events for dashboard observability."""
    path = Path(telemetry_path)
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def load_audit_history(reports_dir: str = "reports") -> List[Dict[str, Any]]:
    """Loads chronological summary metrics across all saved JSON audit reports."""
    rdir = Path(reports_dir)
    if not rdir.exists():
        return []
    records: List[Dict[str, Any]] = []
    for report_file in sorted(rdir.glob("ragguard_report_*.json")):
        try:
            with open(report_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            eval_sum = payload.get("evaluation_summary", {})
            sec_sum = payload.get("security_summary", {})
            gate = payload.get("quality_gate", {})
            ts = payload.get("execution_timestamp", report_file.stem)
            records.append({
                "run": report_file.stem.replace("ragguard_report_", ""),
                "timestamp": ts[:19],
                "quality_gate": gate.get("status", "UNKNOWN"),
                "pass_rate_pct": float(eval_sum.get("pass_rate_pct", 0.0)),
                "faithfulness": float(eval_sum.get("mean_faithfulness", 0.0)),
                "precision_at_3": float(eval_sum.get("mean_precision_at_k", 0.0)),
                "security_score_pct": float(sec_sum.get("security_score_pct", 0.0)),
                "total_samples": int(eval_sum.get("total_samples", 0)),
            })
        except Exception:
            continue
    return records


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
