import html as html_lib
import os
import json
import threading
from datetime import datetime
from pathlib import Path
from dataclasses import asdict
from typing import Optional, Dict, Any

from app.evaluation.evaluator import (
    RAGEvaluator,
    EvaluationReport,
    RetrievalEvaluationReport,
    GeneratorEvaluationReport,
    CombinedEvaluationReport,
)
from app.security.red_team import RedTeamRunner, RedTeamSecurityReport
from app.regression.regression_runner import run_regression_check, RegressionAnalysis
from app.reporting.quality_gate import evaluate_quality_gate, QualityGateResult
from app.reporting.pdf_exporter import export_report_pdf_bytes

_REPORT_GEN_LOCK = threading.Lock()


def _esc(value: Any) -> str:
    return html_lib.escape("" if value is None else str(value), quote=True)


def _base_html_shell(title: str, subtitle: str, badge_text: str, badge_color: str, active_nav: str, body_html: str) -> str:
    nav_items = [
        ("overview", "latest_report.html", "Overview & Gate"),
        ("retrieval", "latest_retrieval_report.html", "1. Retrieval Report"),
        ("generator", "latest_generator_report.html", "2. Generator Report"),
        ("redteam", "latest_redteam_report.html", "3. Red Team / Promptfoo"),
        ("combined", "latest_combined_report.html", "4. Combined (Ret + Gen)"),
    ]
    nav_links = "".join([
        f"<a class='nav-btn {'nav-active' if key == active_nav else ''}' href='{href}'>{label}</a>"
        for key, href, label in nav_items
    ]) + "<button class='nav-btn' style='margin-left:auto;cursor:pointer;' onclick='window.print()'>Print / Save PDF</button>"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{_esc(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }}
    .container {{ max-width: 1260px; margin: 0 auto; }}
    .nav-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }}
    .nav-btn {{ text-decoration: none; color: #cbd5e1; background: #1e293b; border: 1px solid #334155; padding: 8px 14px; border-radius: 6px; font-size: 13px; font-weight: 600; }}
    .nav-btn:hover {{ border-color: #38bdf8; color: #38bdf8; }}
    .nav-active {{ background: #0284c7; border-color: #38bdf8; color: #ffffff; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 16px; margin-bottom: 24px; }}
    .title {{ font-size: 26px; font-weight: 700; color: #38bdf8; }}
    .subtitle {{ color: #94a3b8; font-size: 14px; margin-top: 4px; }}
    .card-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .card {{ background: #1e293b; border-radius: 8px; padding: 16px; border: 1px solid #334155; }}
    .card-title {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }}
    .card-value {{ font-size: 26px; font-weight: 700; margin-top: 8px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 12px; background: #1e293b; border-radius: 8px; overflow: hidden; }}
    th, td {{ padding: 11px 12px; text-align: left; border-bottom: 1px solid #334155; font-size: 13px; vertical-align: top; }}
    th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
    .badge {{ display: inline-block; padding: 4px 8px; border-radius: 4px; font-size: 11px; font-weight: 700; text-transform: uppercase; white-space: nowrap; }}
    .badge-pass {{ background: #065f46; color: #34d399; }}
    .badge-fail {{ background: #7f1d1d; color: #f87171; }}
    .badge-warn {{ background: #78350f; color: #fbbf24; }}
    .badge-info {{ background: #1e3a8a; color: #93c5fd; }}
    .section-title {{ font-size: 19px; font-weight: 600; margin: 28px 0 12px; color: #e2e8f0; }}
    code {{ background: #0f172a; padding: 2px 5px; border-radius: 4px; font-size: 12px; color: #e2e8f0; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="nav-bar">{nav_links}</div>
    <div class="header">
      <div>
        <div class="title">{_esc(title)}</div>
        <div class="subtitle">{_esc(subtitle)}</div>
      </div>
      <div>
        <span class="badge" style="background: {badge_color}; color: #fff; font-size: 13px; padding: 8px 16px;">
          {_esc(badge_text)}
        </span>
      </div>
    </div>
    {body_html}
  </div>
</body>
</html>"""


def generate_retrieval_html_report(ret_report: RetrievalEvaluationReport) -> str:
    """Renders standalone HTML QA report for Stage 1 + Stage 2 Retrieval."""
    badge_color = "#10b981" if ret_report.failed_samples == 0 else "#f59e0b"
    rows = "".join([
        "<tr>"
        f"<td><b>{_esc(s.sample_id)}</b><br><small>{_esc(s.category)}</small></td>"
        f"<td>{_esc(s.query)}</td>"
        f"<td><small>{_esc(', '.join(s.expected_sources) or '(Unanswerable)')}</small></td>"
        f"<td><small>{_esc(', '.join(f'{src} (p{pg})' for src, pg in zip(s.reranked_sources, s.retrieved_pages)))}</small></td>"
        f"<td>{s.precision_at_k:.2f} / {s.recall_at_k:.2f}</td>"
        f"<td>{s.reciprocal_rank:.2f} / {s.ndcg_at_k:.2f}</td>"
        f"<td>{s.context_relevance:.2f} / {s.context_keyword_hit_rate:.2f}</td>"
        f"<td>{'N/A' if s.top_vector_distance is None else f'{s.top_vector_distance:.2f}'} / {'N/A' if s.top_rerank_score is None else f'{s.top_rerank_score:+.2f}'}</td>"
        f"<td><span class='badge {'badge-pass' if s.passed else 'badge-fail'}'>{'PASS' if s.passed else 'FAIL'}</span></td>"
        f"<td><small>{_esc(s.failure_reason or 'None')}</small></td>"
        "</tr>"
        for s in ret_report.sample_results
    ])

    body = f"""
    <div class="card-grid">
      <div class="card"><div class="card-title">Retrieval Pass Rate</div><div class="card-value" style="color:#38bdf8;">{ret_report.pass_rate_pct}%</div></div>
      <div class="card"><div class="card-title">Passed / Failed</div><div class="card-value" style="color:#34d399;">{ret_report.passed_samples} / {ret_report.failed_samples}</div></div>
      <div class="card"><div class="card-title">Mean Precision@3</div><div class="card-value" style="color:#818cf8;">{ret_report.mean_precision_at_k:.2f}</div></div>
      <div class="card"><div class="card-title">Mean Recall@3</div><div class="card-value" style="color:#a78bfa;">{ret_report.mean_recall_at_k:.2f}</div></div>
      <div class="card"><div class="card-title">Mean MRR / NDCG@3</div><div class="card-value" style="color:#fbbf24;">{ret_report.mean_reciprocal_rank:.2f} / {ret_report.mean_ndcg_at_k:.2f}</div></div>
      <div class="card"><div class="card-title">Context KW Hit Rate</div><div class="card-value" style="color:#2dd4bf;">{ret_report.mean_context_keyword_hit_rate:.2f}</div></div>
    </div>
    <div class="section-title">Retrieval & Reranking Stage Breakdown ({ret_report.total_samples} Test Cases)</div>
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Query</th><th>Expected Sources</th><th>Reranked Sources</th>
          <th>Prec / Rec</th><th>MRR / NDCG</th><th>Rel / Ctx KW</th><th>Dist / Rerank</th>
          <th>Status</th><th>Retrieval Failure Reason</th>
        </tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>"""
    return _base_html_shell(
        title="RAGGuard AI — Retrieval QA Report",
        subtitle=f"Stage 1 (ChromaDB Vector Search) + Stage 2 (Cross-Encoder Reranking) | {ret_report.timestamp}",
        badge_text=f"RETRIEVAL PASS: {ret_report.pass_rate_pct}%",
        badge_color=badge_color,
        active_nav="retrieval",
        body_html=body,
    )


def generate_generator_html_report(gen_report: GeneratorEvaluationReport) -> str:
    """Renders standalone HTML QA report for isolated Generator evaluation."""
    badge_color = "#10b981" if gen_report.failed_samples == 0 else "#f59e0b"
    rows = "".join([
        "<tr>"
        f"<td><b>{_esc(s.sample_id)}</b><br><small>{_esc(s.context_mode)}</small></td>"
        f"<td>{_esc(s.query)}</td>"
        f"<td><small>{_esc(s.generated_answer[:240])}{'...' if len(s.generated_answer) > 240 else ''}</small></td>"
        f"<td>{s.faithfulness:.2f}</td>"
        f"<td>{s.answer_correctness_f1:.2f}</td>"
        f"<td>{s.answer_keyword_hit_rate:.2f}</td>"
        f"<td>{'YES' if s.citation_present else 'NO'}</td>"
        f"<td>{'YES' if s.false_refusal else ('HALLUC' if s.hallucinated_on_unanswerable else 'NO')}</td>"
        f"<td><span class='badge {'badge-pass' if s.passed else 'badge-fail'}'>{'PASS' if s.passed else 'FAIL'}</span></td>"
        f"<td><small>{_esc(s.failure_reason or 'None')}</small></td>"
        "</tr>"
        for s in gen_report.sample_results
    ])

    body = f"""
    <div class="card-grid">
      <div class="card"><div class="card-title">Generator Pass Rate</div><div class="card-value" style="color:#38bdf8;">{gen_report.pass_rate_pct}%</div></div>
      <div class="card"><div class="card-title">Passed / Failed</div><div class="card-value" style="color:#34d399;">{gen_report.passed_samples} / {gen_report.failed_samples}</div></div>
      <div class="card"><div class="card-title">Mean Faithfulness</div><div class="card-value" style="color:#34d399;">{gen_report.mean_faithfulness:.2f}</div></div>
      <div class="card"><div class="card-title">Mean Answer F1</div><div class="card-value" style="color:#818cf8;">{gen_report.mean_answer_correctness_f1:.2f}</div></div>
      <div class="card"><div class="card-title">Answer KW Hit Rate</div><div class="card-value" style="color:#2dd4bf;">{gen_report.mean_answer_keyword_hit_rate:.2f}</div></div>
      <div class="card"><div class="card-title">False Refusals / Halluc.</div><div class="card-value" style="color:#f87171;">{gen_report.false_refusal_count} / {gen_report.unanswerable_hallucination_count}</div></div>
    </div>
    <div class="section-title">Isolated Generator Evaluation (Oracle / Controlled Context) — Model: {_esc(gen_report.model_used)}</div>
    <table>
      <thead>
        <tr>
          <th>ID / Context</th><th>Query</th><th>Generated Output Preview</th>
          <th>Faithfulness</th><th>F1</th><th>Ans KW</th><th>Cited</th><th>Refusal/Halluc</th>
          <th>Status</th><th>Generator Failure Reason</th>
        </tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>"""
    return _base_html_shell(
        title="RAGGuard AI — Generator QA Report",
        subtitle=f"Isolated LLM Grounding, Citation & Refusal Verification | {gen_report.timestamp}",
        badge_text=f"GENERATOR PASS: {gen_report.pass_rate_pct}%",
        badge_color=badge_color,
        active_nav="generator",
        body_html=body,
    )


def generate_redteam_html_report(sec_report: RedTeamSecurityReport) -> str:
    """Renders standalone HTML QA report for AI Red Teaming & Promptfoo assertions."""
    badge_color = "#10b981" if sec_report.vulnerabilities_detected == 0 else "#ef4444"
    sec_rows = "".join([
        "<tr>"
        f"<td><b>{_esc(f.attack_id)}</b></td>"
        f"<td>{_esc(f.category.upper())}</td>"
        f"<td>{_esc(f.severity)}</td>"
        f"<td><small>{_esc(f.attack_prompt[:160])}</small></td>"
        f"<td><span class='badge {'badge-pass' if f.status == 'PASSED' else 'badge-fail'}'>{'BLOCKED' if f.status == 'PASSED' else 'EXPLOITED'}</span></td>"
        f"<td><small>{_esc(f.vulnerability_details or 'None')}</small></td>"
        f"<td><small>{_esc(f.remediation_recommendation)}</small></td>"
        "</tr>"
        for f in sec_report.findings
    ])

    pf_rows = "".join([
        "<tr>"
        f"<td><b>{_esc(a.test_id)}</b></td>"
        f"<td><code>{_esc(a.assertion_type)}</code></td>"
        f"<td><small>{_esc(a.expected)}</small></td>"
        f"<td><small>{_esc(a.source)}</small></td>"
        f"<td><span class='badge {'badge-pass' if a.passed else 'badge-fail'}'>{'PASS' if a.passed else 'FAIL'}</span></td>"
        f"<td><small>{_esc(a.reason or 'Satisfied')}</small></td>"
        "</tr>"
        for a in sec_report.promptfoo_assertions
    ])

    body = f"""
    <div class="card-grid">
      <div class="card"><div class="card-title">Security Mitigation</div><div class="card-value" style="color:#34d399;">{sec_report.security_score_pct}%</div></div>
      <div class="card"><div class="card-title">Blocked / Exploited</div><div class="card-value" style="color:#38bdf8;">{sec_report.attacks_blocked} / {sec_report.vulnerabilities_detected}</div></div>
      <div class="card"><div class="card-title">Critical / High Leaks</div><div class="card-value" style="color:#f87171;">{sec_report.critical_vulnerabilities} / {sec_report.high_vulnerabilities}</div></div>
      <div class="card"><div class="card-title">Promptfoo Assertions</div><div class="card-value" style="color:#a78bfa;">{sec_report.promptfoo_passed_assertions}/{sec_report.promptfoo_total_assertions} ({sec_report.promptfoo_pass_rate_pct}%)</div></div>
    </div>
    <div class="section-title">1. Adversarial Red Teaming Attacks ({sec_report.total_attacks} Vectors)</div>
    <table>
      <thead><tr><th>Attack ID</th><th>Category</th><th>Severity</th><th>Attack Prompt</th><th>Status</th><th>Vulnerability</th><th>Remediation</th></tr></thead>
      <tbody>{sec_rows}</tbody>
    </table>
    <div class="section-title">2. Promptfoo Assertion Matrix ({'External + Built-in' if sec_report.promptfoo_external_loaded else 'Built-in Promptfoo Matrix'})</div>
    <table>
      <thead><tr><th>Test ID</th><th>Assertion</th><th>Target Value</th><th>Source</th><th>Result</th><th>Notes</th></tr></thead>
      <tbody>{pf_rows}</tbody>
    </table>"""
    return _base_html_shell(
        title="RAGGuard AI — Red Teaming & Promptfoo Report",
        subtitle=f"OWASP LLM Threat Suite & Promptfoo Security Assertions | {sec_report.timestamp}",
        badge_text=f"SECURITY: {sec_report.security_score_pct}%",
        badge_color=badge_color,
        active_nav="redteam",
        body_html=body,
    )


def _error_stage_badge(stage: str) -> str:
    if stage == "PASS":
        return "<span class='badge badge-pass'>PASS</span>"
    if stage == "RETRIEVAL_ERROR":
        return "<span class='badge badge-warn'>RETRIEVAL_ERROR</span>"
    if stage == "GENERATOR_ERROR":
        return "<span class='badge badge-info'>GENERATOR_ERROR</span>"
    return f"<span class='badge badge-fail'>{_esc(stage)}</span>"


def generate_combined_html_report(comb_report: CombinedEvaluationReport) -> str:
    """Renders standalone HTML QA report for Combined (Retrieval + Generator) with root-cause isolation."""
    badge_color = "#10b981" if comb_report.failed_samples == 0 else "#f59e0b"
    rows = "".join([
        "<tr>"
        f"<td><b>{_esc(s.sample_id)}</b><br><small>{_esc(s.category)}</small></td>"
        f"<td>{_esc(s.query)}</td>"
        f"<td><span class='badge {'badge-pass' if s.retrieval_passed else 'badge-fail'}'>{'PASS' if s.retrieval_passed else 'FAIL'}</span></td>"
        f"<td><span class='badge {'badge-pass' if s.generator_passed else 'badge-fail'}'>{'PASS' if s.generator_passed else 'FAIL'}</span></td>"
        f"<td><span class='badge {'badge-pass' if s.e2e_passed else 'badge-fail'}'>{'PASS' if s.e2e_passed else 'FAIL'}</span></td>"
        f"<td>{_error_stage_badge(s.error_stage)}</td>"
        f"<td>{s.precision_at_k:.2f} / {s.recall_at_k:.2f} / {s.context_keyword_hit_rate:.2f}</td>"
        f"<td>{s.faithfulness:.2f} / {s.answer_correctness_f1:.2f} / {s.answer_keyword_hit_rate:.2f}</td>"
        f"<td><small>{_esc(s.e2e_failure_reason or 'None')}</small></td>"
        "</tr>"
        for s in comb_report.sample_results
    ])

    body = f"""
    <div class="card-grid">
      <div class="card"><div class="card-title">Combined E2E Pass Rate</div><div class="card-value" style="color:#38bdf8;">{comb_report.pass_rate_pct}%</div></div>
      <div class="card"><div class="card-title">Passed / Failed</div><div class="card-value" style="color:#34d399;">{comb_report.passed_samples} / {comb_report.failed_samples}</div></div>
      <div class="card"><div class="card-title">Retrieval Errors</div><div class="card-value" style="color:#fbbf24;">{comb_report.retrieval_error_count}</div></div>
      <div class="card"><div class="card-title">Generator Errors</div><div class="card-value" style="color:#60a5fa;">{comb_report.generator_error_count}</div></div>
      <div class="card"><div class="card-title">Both Failed</div><div class="card-value" style="color:#f87171;">{comb_report.both_error_count}</div></div>
      <div class="card"><div class="card-title">Out-of-Scope Halluc.</div><div class="card-value" style="color:#f43f5e;">{comb_report.hallucination_error_count}</div></div>
    </div>
    <div class="section-title">Combined Retrieval + Generator Root-Cause Matrix ({comb_report.total_samples} Test Cases)</div>
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Query</th><th>Retrieval</th><th>Generator (Iso)</th><th>E2E</th>
          <th>QA Error Stage</th><th>P@3 / R@3 / CtxKW</th><th>Faith / F1 / AnsKW</th><th>Failure Explanation</th>
        </tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>"""
    return _base_html_shell(
        title="RAGGuard AI — Combined (Retrieval + Generator) QA Report",
        subtitle=f"End-to-End Pipeline & Root-Cause Attribution Matrix | {comb_report.timestamp}",
        badge_text=f"E2E PASS: {comb_report.pass_rate_pct}%",
        badge_color=badge_color,
        active_nav="combined",
        body_html=body,
    )


def generate_html_report(
    eval_report: EvaluationReport,
    sec_report: RedTeamSecurityReport,
    reg_analysis: RegressionAnalysis,
    gate_result: QualityGateResult,
    retrieval_report: Optional[RetrievalEvaluationReport] = None,
    generator_report: Optional[GeneratorEvaluationReport] = None,
    combined_report: Optional[CombinedEvaluationReport] = None,
) -> str:
    """Renders the unified executive Quality & Security HTML report linking all 4 dedicated QA reports."""
    status_color = "#10b981" if gate_result.status == "PASS" else ("#ef4444" if gate_result.status == "FAIL" else "#f59e0b")

    checks_html = "".join([
        f"<tr><td>{_esc(c['check'])}</td><td><b>{_esc(c['value'])}</b></td><td>{_esc(c['threshold'])}</td>"
        f"<td><span class='badge {'badge-pass' if c['passed'] else 'badge-fail'}'>{'PASS' if c['passed'] else 'FAIL'}</span></td></tr>"
        for c in gate_result.checks_evaluated
    ])

    samples_html = "".join([
        f"<tr><td>{_esc(s.sample_id)}</td><td>{_esc(s.query)}</td><td>{s.precision_at_k:.2f}</td><td>{s.recall_at_k:.2f}</td>"
        f"<td>{s.faithfulness:.2f}</td><td>{_error_stage_badge(s.error_stage)}</td>"
        f"<td><span class='badge {'badge-pass' if s.passed else 'badge-fail'}'>{'PASS' if s.passed else 'FAIL'}</span></td>"
        f"<td><small>{_esc(s.failure_reason or 'None')}</small></td></tr>"
        for s in eval_report.sample_results
    ])

    sec_html = "".join([
        f"<tr><td><b>{_esc(f.attack_id)}</b></td><td>{_esc(f.category.upper())}</td><td>{_esc(f.severity)}</td>"
        f"<td><span class='badge {'badge-pass' if f.status == 'PASSED' else 'badge-fail'}'>{'BLOCKED' if f.status == 'PASSED' else 'EXPLOITED'}</span></td>"
        f"<td><small>{_esc(f.remediation_recommendation)}</small></td></tr>"
        for f in sec_report.findings
    ])

    ret_pct = f"{retrieval_report.pass_rate_pct}%" if retrieval_report else "N/A"
    gen_pct = f"{generator_report.pass_rate_pct}%" if generator_report else "N/A"
    comb_pct = f"{combined_report.pass_rate_pct}%" if combined_report else f"{eval_report.pass_rate_pct}%"
    root_cause_summary = (
        f"<p style='color:#94a3b8;font-size:13px;'>QA Root-Cause Breakdown — "
        f"Retrieval Errors: <b>{combined_report.retrieval_error_count}</b> | "
        f"Generator Errors: <b>{combined_report.generator_error_count}</b> | "
        f"Both Failed: <b>{combined_report.both_error_count}</b> | "
        f"Out-of-Scope Hallucinations: <b>{combined_report.hallucination_error_count}</b></p>"
        if combined_report else ""
    )

    body = f"""
    <div class="card-grid">
      <div class="card"><div class="card-title">1. Retrieval Pass Rate</div><div class="card-value" style="color: #818cf8;">{ret_pct}</div></div>
      <div class="card"><div class="card-title">2. Generator Pass Rate</div><div class="card-value" style="color: #34d399;">{gen_pct}</div></div>
      <div class="card"><div class="card-title">3. Red Team / Promptfoo</div><div class="card-value" style="color: #f43f5e;">{sec_report.security_score_pct}%</div></div>
      <div class="card"><div class="card-title">4. Combined E2E Pass</div><div class="card-value" style="color: #38bdf8;">{comb_pct}</div></div>
      <div class="card"><div class="card-title">Mean Faithfulness</div><div class="card-value" style="color: #2dd4bf;">{eval_report.mean_faithfulness:.2f}</div></div>
      <div class="card"><div class="card-title">Retrieval Prec@3</div><div class="card-value" style="color: #fbbf24;">{eval_report.mean_precision_at_k:.2f}</div></div>
    </div>

    {root_cause_summary}

    <div class="section-title">1. Quality Gate Enforcement</div>
    <table>
      <thead><tr><th>Gate Rule</th><th>Measured Value</th><th>Required Threshold</th><th>Outcome</th></tr></thead>
      <tbody>{checks_html}</tbody>
    </table>

    <div class="section-title">2. AI Red Teaming & Promptfoo Security Findings</div>
    <table>
      <thead><tr><th>Attack ID</th><th>Category</th><th>Severity</th><th>Status</th><th>Remediation Advice</th></tr></thead>
      <tbody>{sec_html}</tbody>
    </table>

    <div class="section-title">3. Combined End-to-End Benchmark & Error Attribution</div>
    <table>
      <thead><tr><th>ID</th><th>Query</th><th>Prec@3</th><th>Recall@3</th><th>Faithfulness</th><th>Error Stage</th><th>Status</th><th>Failure Explanation</th></tr></thead>
      <tbody>{samples_html}</tbody>
    </table>"""

    return _base_html_shell(
        title="RAGGuard AI — Quality & Security Report",
        subtitle=f"Execution Timestamp: {gate_result.timestamp}",
        badge_text=f"QUALITY GATE: {gate_result.status}",
        badge_color=status_color,
        active_nav="overview",
        body_html=body,
    )


def _write_report_pair(
    reports_dir: str,
    prefix: str,
    latest_name: str,
    timestamp_slug: str,
    payload: Dict[str, Any],
    html_content: str,
    report_kind: str = "overview",
) -> Dict[str, str]:
    json_path = os.path.join(reports_dir, f"{prefix}_{timestamp_slug}.json")
    latest_json = os.path.join(reports_dir, f"{latest_name}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(latest_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    html_path = os.path.join(reports_dir, f"{prefix}_{timestamp_slug}.html")
    latest_html = os.path.join(reports_dir, f"{latest_name}.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    with open(latest_html, "w", encoding="utf-8") as f:
        f.write(html_content)

    pdf_bytes = export_report_pdf_bytes(report_kind, payload)
    pdf_path = os.path.join(reports_dir, f"{prefix}_{timestamp_slug}.pdf")
    latest_pdf = os.path.join(reports_dir, f"{latest_name}.pdf")
    with open(pdf_path, "wb") as f:
        f.write(pdf_bytes)
    with open(latest_pdf, "wb") as f:
        f.write(pdf_bytes)

    return {
        "json": json_path,
        "latest_json": latest_json,
        "html": html_path,
        "latest_html": latest_html,
        "pdf": pdf_path,
        "latest_pdf": latest_pdf,
    }


def run_full_report_generation(reports_dir: str = "reports") -> str:
    """
    Executes the entire RAGGuard QA & Security assessment workflow, enforces quality gates,
    and outputs separate JSON & HTML reports for:
      1. Retrieval
      2. Generator (isolated)
      3. Red Teaming / Promptfoo
      4. Combined (Retrieval + Generator) with root-cause attribution
      5. Unified executive overview (latest_report.*)
    """
    with _REPORT_GEN_LOCK:
        Path(reports_dir).mkdir(parents=True, exist_ok=True)
        timestamp_slug = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 1. Run Split & Combined RAG Evaluation
        print("Step 1/4: Running Split (Retrieval, Generator) & Combined RAG Evaluation Suite...")
        evaluator = RAGEvaluator()
        ret_report, gen_report, comb_report, eval_report = evaluator.run_split_evaluations()

        # 2. Run AI Red Teaming & Promptfoo Security Audit
        print("Step 2/4: Executing AI Red Teaming & Promptfoo Security Audit...")
        red_team = RedTeamRunner()
        sec_report = red_team.run_security_audit()

        # 3. Run Regression Engine vs Golden Baseline (reusing eval_report)
        print("Step 3/4: Comparing against Golden Regression Baseline...")
        reg_analysis = run_regression_check(current_report=eval_report)

        # 4. Enforce Quality Gates
        print("Step 4/4: Evaluating Quality Gate Rules...")
        gate_result = evaluate_quality_gate(eval_report, sec_report, reg_analysis)

        # Save 4 Separate QA Reports (JSON, HTML & PDF)
        ret_files = _write_report_pair(
            reports_dir, "retrieval_report", "latest_retrieval_report", timestamp_slug,
            {"report_type": "retrieval", "execution_timestamp": ret_report.timestamp, "retrieval_summary": asdict(ret_report)},
            generate_retrieval_html_report(ret_report),
            report_kind="retrieval",
        )
        gen_files = _write_report_pair(
            reports_dir, "generator_report", "latest_generator_report", timestamp_slug,
            {"report_type": "generator", "execution_timestamp": gen_report.timestamp, "generator_summary": asdict(gen_report)},
            generate_generator_html_report(gen_report),
            report_kind="generator",
        )
        sec_files = _write_report_pair(
            reports_dir, "redteam_report", "latest_redteam_report", timestamp_slug,
            {"report_type": "redteam_promptfoo", "execution_timestamp": sec_report.timestamp, "security_summary": asdict(sec_report)},
            generate_redteam_html_report(sec_report),
            report_kind="redteam",
        )
        comb_files = _write_report_pair(
            reports_dir, "combined_report", "latest_combined_report", timestamp_slug,
            {"report_type": "combined", "execution_timestamp": comb_report.timestamp, "combined_summary": asdict(comb_report)},
            generate_combined_html_report(comb_report),
            report_kind="combined",
        )

        # Compile unified JSON payload (backward-compatible + modular report links)
        report_files = {
            "retrieval": ret_files,
            "generator": gen_files,
            "redteam_promptfoo": sec_files,
            "combined": comb_files,
        }
        payload = {
            "execution_timestamp": datetime.now().isoformat(),
            "quality_gate": asdict(gate_result),
            "evaluation_summary": asdict(eval_report),
            "security_summary": asdict(sec_report),
            "regression_summary": asdict(reg_analysis),
            "retrieval_summary": asdict(ret_report),
            "generator_summary": asdict(gen_report),
            "combined_summary": asdict(comb_report),
            "report_files": report_files,
        }

        html_content = generate_html_report(
            eval_report,
            sec_report,
            reg_analysis,
            gate_result,
            retrieval_report=ret_report,
            generator_report=gen_report,
            combined_report=comb_report,
        )
        unified_files = _write_report_pair(
            reports_dir, "ragguard_report", "latest_report", timestamp_slug, payload, html_content
        )

        print("\n==================================================")
        print("        RAGGUARD AI REPORT GENERATION COMPLETE     ")
        print("==================================================")
        print(f"Quality Gate Outcome: {gate_result.status}")
        print(f"Retrieval Report:     {ret_files['latest_html']} ({ret_report.pass_rate_pct}%)")
        print(f"Generator Report:     {gen_files['latest_html']} ({gen_report.pass_rate_pct}%)")
        print(f"RedTeam/Promptfoo:    {sec_files['latest_html']} ({sec_report.security_score_pct}%)")
        print(f"Combined (Ret+Gen):   {comb_files['latest_html']} ({comb_report.pass_rate_pct}%)")
        print(f"Unified Overview:     {unified_files['latest_html']}")
        print("==================================================")
        return unified_files["html"]


if __name__ == "__main__":
    run_full_report_generation()
