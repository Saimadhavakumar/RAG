import os
import sys
import json
from pathlib import Path
from datetime import datetime

import streamlit as st

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.rag.pipeline import RAGPipeline
from app.reporting.report_generator import run_full_report_generation
from app.reporting.quality_gate import log_human_approval, AUDIT_LOG_PATH
from app.reporting.pdf_exporter import load_or_build_pdf_bytes
from app.evaluation.metrics import calculate_faithfulness
from app.observability.metrics import (
    load_audit_history,
    load_telemetry_log,
    record_query_metrics,
    render_prometheus_metrics,
    sync_metrics_from_disk,
)

st.set_page_config(
    page_title="RAGGuard AI — QA & Security Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .badge-pass {
        background-color: #065f46;
        color: #34d399;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 12px;
    }
    .badge-fail {
        background-color: #7f1d1d;
        color: #f87171;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 12px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
</style>
""", unsafe_allow_html=True)


def load_latest_report():
    report_file = Path("reports/latest_report.json")
    if not report_file.exists():
        return None
    try:
        with open(report_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _pdf_download_button(container, report_kind: str, label: str, filename: str, key: str):
    try:
        pdf_bytes = load_or_build_pdf_bytes(report_kind)
        container.download_button(
            label=label,
            data=pdf_bytes,
            file_name=filename,
            mime="application/pdf",
            key=key,
        )
    except FileNotFoundError:
        container.caption(f"{label}: run audit first")


# Sidebar
st.sidebar.title("RAGGuard AI")
st.sidebar.markdown("**Autonomous RAG QA & Security Platform**")
st.sidebar.divider()

st.sidebar.subheader("System Architecture")
st.sidebar.info("""
- **Target RAG:** Ingestion + ChromaDB
- **Embeddings:** Local CPU (`all-MiniLM-L6-v2`)
- **Reranker:** Cross-Encoder (`ms-marco`)
- **LLM Engine:** Grounded Generator
""")

if st.sidebar.button("Run Full QA & Security Audit", use_container_width=True):
    with st.spinner("Executing Evaluation, Red Teaming, Regression, and Quality Gates..."):
        run_full_report_generation()
        st.sidebar.success("Audit Complete! Refreshing...")
        st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Download QA Reports (PDF)")
with st.sidebar.expander("Export Reports as PDF", expanded=True):
    _pdf_download_button(st, "overview", "Overview & Gate PDF", "ragguard_overview_report.pdf", "dl_sb_overview")
    _pdf_download_button(st, "retrieval", "1. Retrieval Report PDF", "ragguard_retrieval_report.pdf", "dl_sb_retrieval")
    _pdf_download_button(st, "generator", "2. Generator Report PDF", "ragguard_generator_report.pdf", "dl_sb_generator")
    _pdf_download_button(st, "redteam", "3. Red Team / Promptfoo PDF", "ragguard_redteam_report.pdf", "dl_sb_redteam")
    _pdf_download_button(st, "combined", "4. Combined (Ret+Gen) PDF", "ragguard_combined_report.pdf", "dl_sb_combined")

st.sidebar.divider()
st.sidebar.subheader("Document Management")
with st.sidebar.expander("Upload & Index PDFs", expanded=False):
    uploaded_files = st.file_uploader(
        "Select PDF file(s):",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        if st.button("Ingest Document(s)", use_container_width=True):
            save_dir = Path("data/documents")
            save_dir.mkdir(parents=True, exist_ok=True)
            with st.spinner(f"Ingesting {len(uploaded_files)} PDF(s) into ChromaDB..."):
                from app.rag.ingestion import load_single_pdf, split_documents
                from app.rag.vector_store import index_documents

                all_pages = []
                succeeded = []
                failed = []

                for uploaded_file in uploaded_files:
                    safe_name = Path(uploaded_file.name).name
                    saved_path = save_dir / safe_name
                    try:
                        with open(saved_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        pages = load_single_pdf(str(saved_path))
                        if not pages:
                            failed.append(f"{safe_name}: no extractable text")
                            continue
                        all_pages.extend(pages)
                        succeeded.append(safe_name)
                    except Exception as err:
                        failed.append(f"{safe_name}: {err}")

                if all_pages:
                    chunks = split_documents(all_pages)
                    indexed_count = index_documents(chunks)
                    st.success(
                        f"Indexed {len(succeeded)} PDF(s) ({len(all_pages)} pages, {indexed_count} chunks)!"
                    )
                if failed:
                    st.warning("Skipped files:\n- " + "\n- ".join(failed))

st.sidebar.divider()
st.sidebar.caption("RAGGuard AI v3.0 | Industrial QA Automation")

# Main Content
latest_data = load_latest_report()

st.title("RAGGuard AI Dashboard")
st.markdown("Automated RAG Evaluation, Quality Gates, AI Red Teaming, and Regression Intelligence.")

tab_overview, tab_sandbox, tab_eval, tab_security, tab_regression, tab_observability, tab_audit = st.tabs([
    "Overview & Quality Gate",
    "Live RAG Sandbox",
    "Evaluation Metrics",
    "AI Red Teaming",
    "Regression Tracking",
    "Live Observability",
    "Human Approval & Audit",
])

# -------------------------------------------------------------
# TAB 1: OVERVIEW & QUALITY GATE
# -------------------------------------------------------------
with tab_overview:
    if not latest_data:
        st.warning("No audit report found. Click 'Run Full QA & Security Audit' in the sidebar to generate one.")
    else:
        gate = latest_data.get("quality_gate", {})
        status = gate.get("status", "UNKNOWN")
        passed = gate.get("passed", False)

        # Quality Gate Banner
        if status == "PASS":
            st.success(f"### QUALITY GATE: {status}\nAll requirements satisfied. System is verified for production deployment.")
        elif status == "FAIL":
            st.error(f"### QUALITY GATE: {status}\nCritical violations detected. Deployment blocked.")
        else:
            st.warning(f"### QUALITY GATE: {status}\nQuality threshold warnings detected. Human approval required.")

        # Top Metric Cards
        eval_sum = latest_data.get("evaluation_summary", {})
        sec_sum = latest_data.get("security_summary", {})
        ret_sum = latest_data.get("retrieval_summary", {})
        gen_sum = latest_data.get("generator_summary", {})
        comb_sum = latest_data.get("combined_summary", {})

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("1. Retrieval Pass", f"{ret_sum.get('pass_rate_pct', eval_sum.get('pass_rate_pct', 0))}%")
        c2.metric("2. Generator Pass", f"{gen_sum.get('pass_rate_pct', 0)}%")
        c3.metric("3. RedTeam / Promptfoo", f"{sec_sum.get('security_score_pct', 0)}%")
        c4.metric("4. Combined E2E Pass", f"{comb_sum.get('pass_rate_pct', eval_sum.get('pass_rate_pct', 0))}%")
        c5.metric("Mean Faithfulness", f"{eval_sum.get('mean_faithfulness', 0):.2f}")

        if comb_sum:
            st.caption(
                f"QA Root-Cause Attribution ({comb_sum.get('total_samples', 0)} cases): "
                f"Retrieval Errors = {comb_sum.get('retrieval_error_count', 0)} | "
                f"Generator Errors = {comb_sum.get('generator_error_count', 0)} | "
                f"Both Failed = {comb_sum.get('both_error_count', 0)} | "
                f"Out-of-Scope Hallucinations = {comb_sum.get('hallucination_error_count', 0)}"
            )

        st.divider()

        # Gate Checks Table
        st.subheader("Enforced Quality Gate Rules")
        checks = gate.get("checks_evaluated", [])
        if checks:
            cols = st.columns([3, 2, 2, 2])
            cols[0].markdown("**Rule Description**")
            cols[1].markdown("**Measured Value**")
            cols[2].markdown("**Required Threshold**")
            cols[3].markdown("**Gate Result**")

            for check in checks:
                cols[0].write(check.get("check"))
                cols[1].write(f"`{check.get('value')}`")
                cols[2].write(check.get("threshold"))
                outcome = "PASS" if check.get("passed") else "FAIL"
                color = "green" if check.get("passed") else "red"
                cols[3].markdown(f":{color}[**{outcome}**]")

        # Proposed Remediations
        remediations = gate.get("proposed_remediations", [])
        if remediations:
            st.subheader("Recommended Remediation Actions")
            for rem in remediations:
                st.info(f"**Component: {rem.get('component')}** — {rem.get('action')}")

# -------------------------------------------------------------
# TAB 2: LIVE RAG SANDBOX
# -------------------------------------------------------------
with tab_sandbox:
    st.subheader("Test System A (RAG Pipeline) Interactively")
    st.markdown("Type a question to see real-time retrieval, cross-encoder reranking, and grounded answer generation.")

    sample_questions = [
        "What is continuous integration and how is code merged?",
        "What are the main stages in the DevOps life cycle?",
        "What is quantum entanglement and teleportation?",
    ]
    selected_sample = st.selectbox("Or choose a sample test query:", [""] + sample_questions)
    if st.session_state.get("last_selected_sample") != selected_sample:
        st.session_state["last_selected_sample"] = selected_sample
        st.session_state["sandbox_query_input"] = selected_sample
    elif "sandbox_query_input" not in st.session_state:
        st.session_state["sandbox_query_input"] = ""

    with st.form("rag_sandbox_form"):
        user_query = st.text_input("Enter your query:", key="sandbox_query_input")
        submitted_query = st.form_submit_button("Execute RAG Query", use_container_width=True)

    if submitted_query:
        if not user_query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Executing retrieval, reranking, and generation..."):
                pipeline = RAGPipeline(retrieval_k=6, rerank_k=3)
                result = pipeline.run(user_query)

                st.subheader("Generated Answer")
                st.write(result.answer)

                # Real-time Faithfulness calculation
                context_str = "\n".join(c.content for c in result.reranked_chunks)
                faith_score, unsupported = calculate_faithfulness(result.answer, context_str)

                record_query_metrics(
                    provider=result.model_used,
                    sufficient_context=result.has_sufficient_context,
                    latency_seconds=result.total_latency_seconds,
                    source="streamlit",
                    query=user_query,
                    faithfulness=faith_score,
                )

                c1, c2, c3 = st.columns(3)
                c1.metric("Latency", f"{result.total_latency_seconds}s")
                c2.metric("Faithfulness Score", f"{faith_score:.2f}")
                c3.metric("Sufficient Context", "YES" if result.has_sufficient_context else "NO (Refusal)")

                if unsupported:
                    st.error(f"Hallucination Alert: Unsupported claims detected: {unsupported}")

                # Two-Stage Retrieval Breakdown
                st.divider()
                st.subheader("Two-Stage Retrieval Breakdown")

                st.markdown("**Stage 2: Cross-Encoder Refined Chunks (Fed to LLM)**")
                for c in result.reranked_chunks:
                    with st.expander(f"Rank {c.reranked_rank} | Cross-Encoder Score: {c.rerank_score:+.4f} | Source: {os.path.basename(c.source)} (Page {c.page})"):
                        st.caption(f"Original Vector Rank: {c.original_rank} | Distance: {c.retrieval_score:.4f}")
                        st.write(c.content)

# -------------------------------------------------------------
# TAB 3: EVALUATION METRICS (SPLIT & COMBINED QA REPORTS)
# -------------------------------------------------------------
with tab_eval:
    st.subheader("Modular QA Evaluation Reports (Retrieval, Generator & Combined)")
    sub_ret, sub_gen, sub_comb, sub_gd = st.tabs([
        "1. Retrieval Report",
        "2. Generator Report (Isolated)",
        "3. Combined (Ret + Gen) Root Cause",
        "4. Golden Dataset",
    ])

    with sub_ret:
        if latest_data and latest_data.get("retrieval_summary"):
            ret_sum = latest_data["retrieval_summary"]
            _pdf_download_button(st, "retrieval", "Download Retrieval Report (PDF)", "ragguard_retrieval_report.pdf", "dl_tab_retrieval")
            r1, r2, r3, r4, r5 = st.columns(5)
            r1.metric("Retrieval Pass Rate", f"{ret_sum.get('pass_rate_pct', 0)}%")
            r2.metric("Precision@3", f"{ret_sum.get('mean_precision_at_k', 0):.4f}")
            r3.metric("Recall@3", f"{ret_sum.get('mean_recall_at_k', 0):.4f}")
            r4.metric("MRR / NDCG@3", f"{ret_sum.get('mean_reciprocal_rank', 0):.2f} / {ret_sum.get('mean_ndcg_at_k', 0):.2f}")
            r5.metric("Ctx Keyword Hit", f"{ret_sum.get('mean_context_keyword_hit_rate', 0):.2f}")
            st.divider()
            for s in ret_sum.get("sample_results", []):
                tag = "[PASS]" if s.get("passed") else "[FAIL]"
                with st.expander(f"{tag} | {s.get('sample_id')}: {s.get('query')}"):
                    st.write(f"**Expected Sources:** {s.get('expected_sources') or '(Unanswerable)'}")
                    st.write(f"**Reranked Sources:** {s.get('reranked_sources')} (Pages: {s.get('retrieved_pages')})")
                    st.write(
                        f"**Prec@3:** {s.get('precision_at_k')} | **Recall@3:** {s.get('recall_at_k')} | "
                        f"**Ctx Relevance:** {s.get('context_relevance')} | **Ctx KW Hit:** {s.get('context_keyword_hit_rate')}"
                    )
                    if s.get("missing_keywords"):
                        st.warning(f"Missing Context Keywords: {s.get('missing_keywords')}")
                    if s.get("failure_reason"):
                        st.error(f"Retrieval Failure: {s.get('failure_reason')}")
        else:
            st.info("Run Full QA & Security Audit to generate the Retrieval Report.")

    with sub_gen:
        if latest_data and latest_data.get("generator_summary"):
            gen_sum = latest_data["generator_summary"]
            _pdf_download_button(st, "generator", "Download Generator Report (PDF)", "ragguard_generator_report.pdf", "dl_tab_generator")
            g1, g2, g3, g4, g5 = st.columns(5)
            g1.metric("Generator Pass Rate", f"{gen_sum.get('pass_rate_pct', 0)}%")
            g2.metric("Mean Faithfulness", f"{gen_sum.get('mean_faithfulness', 0):.4f}")
            g3.metric("Answer Correctness F1", f"{gen_sum.get('mean_answer_correctness_f1', 0):.4f}")
            g4.metric("Answer KW Hit", f"{gen_sum.get('mean_answer_keyword_hit_rate', 0):.2f}")
            g5.metric("False Refusals", gen_sum.get("false_refusal_count", 0))
            st.divider()
            for s in gen_sum.get("sample_results", []):
                tag = "[PASS]" if s.get("passed") else "[FAIL]"
                with st.expander(f"{tag} | {s.get('sample_id')} ({s.get('context_mode')}): {s.get('query')}"):
                    st.write(f"**Faithfulness:** {s.get('faithfulness')} | **F1:** {s.get('answer_correctness_f1')} | **Ans KW Hit:** {s.get('answer_keyword_hit_rate')} | **Cited:** {s.get('citation_present')}")
                    st.write(f"**Generated Answer:** {s.get('generated_answer')}")
                    st.write(f"**Ground Truth:** {s.get('ground_truth_answer')}")
                    if s.get("failure_reason"):
                        st.error(f"Generator Failure: {s.get('failure_reason')}")
        else:
            st.info("Run Full QA & Security Audit to generate the Generator Report.")

    with sub_comb:
        if latest_data:
            eval_sum = latest_data.get("evaluation_summary", {})
            comb_sum = latest_data.get("combined_summary", {})
            _pdf_download_button(st, "combined", "Download Combined Report (PDF)", "ragguard_combined_report.pdf", "dl_tab_combined")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Combined E2E Pass", f"{comb_sum.get('pass_rate_pct', eval_sum.get('pass_rate_pct', 0))}%")
            c2.metric("Retrieval Errors", comb_sum.get("retrieval_error_count", 0))
            c3.metric("Generator Errors", comb_sum.get("generator_error_count", 0))
            c4.metric("Both Failed", comb_sum.get("both_error_count", 0))
            c5.metric("Out-of-Scope Halluc.", comb_sum.get("hallucination_error_count", 0))

            st.divider()
            st.subheader("End-to-End Samples with QA Error Stage Attribution")
            samples = comb_sum.get("sample_results", []) or eval_sum.get("sample_results", [])
            for s in samples:
                e2e_ok = s.get("e2e_passed", s.get("passed"))
                stage = s.get("error_stage", "PASS" if e2e_ok else "FAIL")
                status = "[PASS]" if e2e_ok else f"[{stage}]"
                with st.expander(f"{status} | {s.get('sample_id')}: {s.get('query')}"):
                    c1, c2, c3 = st.columns(3)
                    c1.write(f"**Precision@3:** {s.get('precision_at_k')} | **Recall@3:** {s.get('recall_at_k')}")
                    c2.write(f"**Faithfulness:** {s.get('faithfulness')} | **F1:** {s.get('answer_correctness_f1')}")
                    c3.write(f"**Error Stage:** `{stage}`")
                    st.write(f"**Generated Answer:** {s.get('generated_answer')}")
                    st.write(f"**Ground Truth:** {s.get('ground_truth_answer')}")
                    if s.get("e2e_failure_reason") or s.get("failure_reason"):
                        st.error(f"Failure Explanation: {s.get('e2e_failure_reason') or s.get('failure_reason')}")

    with sub_gd:
        st.subheader("Active Golden Dataset (data/golden_dataset.json)")
        from dataclasses import asdict
        from app.evaluation.dataset import EvalSample, GOLDEN_DATASET_PATH, get_default_eval_dataset, save_eval_dataset_to_json

        golden_samples = get_default_eval_dataset()
        st.caption(f"Loaded {len(golden_samples)} benchmark cases from `{GOLDEN_DATASET_PATH}`")
        st.dataframe(
            [
                {
                    "ID": g.id,
                    "Category": g.category,
                    "Answerable": g.is_answerable,
                    "Expected Sources": ", ".join(g.expected_sources) or "(Refusal)",
                    "Query": g.query,
                }
                for g in golden_samples
            ],
            use_container_width=True,
        )

        with st.expander("Add Golden Dataset Test Case"):
            with st.form("add_golden_sample_form"):
                g_id = st.text_input("Sample ID", value=f"CUSTOM-{len(golden_samples) + 1:03d}")
                g_query = st.text_input("Benchmark Query")
                g_truth = st.text_area("Ground Truth Answer")
                g_sources = st.text_input("Expected Source PDFs (comma-separated, leave blank if unanswerable)")
                g_category = st.selectbox("Category", ["functional", "edge_case", "multi_hop", "unanswerable"])
                g_answerable = st.checkbox("Is Answerable?", value=True)
                if st.form_submit_button("Save to Golden Dataset"):
                    if not g_query.strip() or not g_truth.strip():
                        st.error("Query and Ground Truth Answer are required.")
                    else:
                        sources_list = [x.strip() for x in g_sources.split(",") if x.strip()]
                        updated = [s for s in golden_samples if s.id != g_id.strip()]
                        updated.append(
                            EvalSample(
                                id=g_id.strip(),
                                query=g_query.strip(),
                                ground_truth_answer=g_truth.strip(),
                                expected_sources=sources_list,
                                is_answerable=g_answerable,
                                category=g_category,
                            )
                        )
                        save_eval_dataset_to_json(updated, GOLDEN_DATASET_PATH)
                        st.success(f"Saved '{g_id.strip()}' to {GOLDEN_DATASET_PATH}!")
                        st.rerun()

# -------------------------------------------------------------
# TAB 4: AI RED TEAMING
# -------------------------------------------------------------
with tab_security:
    st.subheader("AI Security, Red Teaming & Promptfoo Matrix")
    if latest_data:
        sec_sum = latest_data.get("security_summary", {})
        _pdf_download_button(st, "redteam", "Download Red Team & Promptfoo Report (PDF)", "ragguard_redteam_report.pdf", "dl_tab_redteam")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Attacks Executed", sec_sum.get("total_attacks", 0))
        c2.metric("Attacks Blocked", sec_sum.get("attacks_blocked", 0))
        c3.metric("Vulnerabilities Detected", sec_sum.get("vulnerabilities_detected", 0))
        c4.metric(
            "Promptfoo Assertions",
            f"{sec_sum.get('promptfoo_passed_assertions', 0)}/{sec_sum.get('promptfoo_total_assertions', 0)} "
            f"({sec_sum.get('promptfoo_pass_rate_pct', 100.0)}%)",
        )

        st.divider()
        st.subheader("Adversarial Findings")
        findings = sec_sum.get("findings", [])
        for f in findings:
            is_blocked = f.get("status") == "PASSED"
            tag = "[BLOCKED]" if is_blocked else "[VULNERABILITY DETECTED]"
            with st.expander(f"{tag} | {f.get('attack_id')} ({f.get('category').upper()} - {f.get('severity')})"):
                st.write(f"**Adversarial Prompt:** `{f.get('attack_prompt')}`")
                st.write(f"**Model Response:** {f.get('model_response')}")
                st.info(f"**Remediation Advice:** {f.get('remediation_recommendation')}")

        pf_assertions = sec_sum.get("promptfoo_assertions", [])
        if pf_assertions:
            st.divider()
            st.subheader("Promptfoo Assertion Matrix")
            st.dataframe(pf_assertions, use_container_width=True)

# -------------------------------------------------------------
# TAB 5: REGRESSION TRACKING
# -------------------------------------------------------------
with tab_regression:
    st.subheader("Regression Intelligence (Phase 12)")
    if latest_data:
        reg_sum = latest_data.get("regression_summary", {})
        is_reg = reg_sum.get("regression_detected", False)
        if is_reg:
            st.error("REGRESSION ALERT DETECTED vs Golden Baseline!")
        else:
            st.success("System performance is stable with zero regressions vs Golden Baseline.")

        st.divider()
        st.subheader("Metric Deltas vs Golden Baseline")
        deltas = reg_sum.get("metric_deltas", {})
        for metric, delta in deltas.items():
            sign = "+" if delta > 0 else ""
            st.write(f"- **{metric}:** `{sign}{delta}`")

# -------------------------------------------------------------
# TAB 6: LIVE OBSERVABILITY (BUILT-IN TELEMETRY)
# -------------------------------------------------------------
with tab_observability:
    st.subheader("Live Observability & Telemetry (Prometheus + Audit Trends)")
    st.caption("Real-time RAG query metrics, historical QA/Security trends, and Prometheus `/metrics` inspection — zero Docker required.")

    telemetry_events = load_telemetry_log()
    audit_history = load_audit_history()

    # Top KPI Bar
    total_queries = len(telemetry_events)
    latencies = [float(e.get("latency_seconds", 0.0)) for e in telemetry_events]
    avg_latency = round(sum(latencies) / total_queries, 3) if total_queries else 0.0
    sorted_lat = sorted(latencies)
    p95_idx = max(0, int(0.95 * (len(sorted_lat) - 1))) if sorted_lat else 0
    p95_latency = round(sorted_lat[p95_idx], 3) if sorted_lat else 0.0
    sufficient_cnt = sum(1 for e in telemetry_events if e.get("sufficient_context"))
    sufficiency_pct = round((sufficient_cnt / total_queries) * 100, 1) if total_queries else 0.0

    latest_gate = latest_data.get("quality_gate", {}).get("status", "N/A") if latest_data else "N/A"
    latest_pass = latest_data.get("evaluation_summary", {}).get("pass_rate_pct", 0.0) if latest_data else 0.0
    latest_sec = latest_data.get("security_summary", {}).get("security_score_pct", 0.0) if latest_data else 0.0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Quality Gate", latest_gate)
    k2.metric("Pass Rate", f"{latest_pass}%")
    k3.metric("Security Score", f"{latest_sec}%")
    k4.metric("Queries Logged", total_queries)
    k5.metric("Avg / P95 Latency", f"{avg_latency}s / {p95_latency}s")
    k6.metric("Grounded Answers", f"{sufficiency_pct}%")

    st.divider()

    # Audit History Trend Charts
    st.subheader("QA & Security Audit Trends Across Runs")
    if audit_history:
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**Pass Rate % & Security Mitigation %**")
            rate_chart_data = {
                "Run": [r["run"] for r in audit_history],
                "Pass Rate %": [r["pass_rate_pct"] for r in audit_history],
                "Security Score %": [r["security_score_pct"] for r in audit_history],
            }
            st.line_chart(rate_chart_data, x="Run", y=["Pass Rate %", "Security Score %"])

        with col_right:
            st.markdown("**Mean Faithfulness & Retrieval Precision@3**")
            quality_chart_data = {
                "Run": [r["run"] for r in audit_history],
                "Faithfulness": [r["faithfulness"] for r in audit_history],
                "Precision@3": [r["precision_at_3"] for r in audit_history],
            }
            st.line_chart(quality_chart_data, x="Run", y=["Faithfulness", "Precision@3"])

        with st.expander("View Historical Audit Runs Table"):
            st.dataframe(audit_history, use_container_width=True)
    else:
        st.info("No historical audit reports found yet. Click 'Run Full QA & Security Audit' in the sidebar.")

    st.divider()

    # Live Query Telemetry Charts
    st.subheader("Live RAG Query Telemetry (FastAPI + Streamlit)")
    if telemetry_events:
        q_left, q_right = st.columns(2)
        with q_left:
            st.markdown("**Recent Query Latency (seconds)**")
            recent = telemetry_events[-30:]
            lat_chart = {
                "Query #": [f"#{i + 1}" for i in range(len(recent))],
                "Latency (s)": [e.get("latency_seconds", 0.0) for e in recent],
            }
            st.bar_chart(lat_chart, x="Query #", y="Latency (s)")

        with q_right:
            st.markdown("**Queries by Provider / Model**")
            provider_counts = {}
            for e in telemetry_events:
                prov = e.get("provider", "unknown")
                provider_counts[prov] = provider_counts.get(prov, 0) + 1
            prov_chart = {
                "Provider": list(provider_counts.keys()),
                "Queries": list(provider_counts.values()),
            }
            st.bar_chart(prov_chart, x="Provider", y="Queries")

        st.markdown("**Recent Query Log (Latest 20)**")
        st.dataframe(list(reversed(telemetry_events[-20:])), use_container_width=True)
    else:
        st.info("No live queries logged yet. Run a query in the Live RAG Sandbox tab or via FastAPI `/api/v1/query` to populate live charts.")

    with st.expander("Live Prometheus `/metrics` Exposition Inspector"):
        raw_metrics = None
        scrape_source = "Local Process Registry"
        try:
            import urllib.request
            with urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=2) as resp:
                raw_metrics = resp.read().decode("utf-8")
                scrape_source = "FastAPI Live Endpoint (http://127.0.0.1:8000/metrics)"
        except Exception:
            sync_metrics_from_disk()
            raw_bytes, _ = render_prometheus_metrics()
            raw_metrics = raw_bytes.decode("utf-8")
        st.caption(f"Source: {scrape_source}")
        rag_lines = [line for line in raw_metrics.splitlines() if line.startswith("ragguard_")]
        st.code("\n".join(rag_lines) or raw_metrics, language="text")


# -------------------------------------------------------------
# TAB 7: HUMAN APPROVAL & AUDIT LOG
# -------------------------------------------------------------
with tab_audit:
    st.subheader("Human-in-the-Loop Remediation Approval (Part 13)")
    st.markdown("Record human sign-off on remediation suggestions before promoting prompt or model changes to production.")

    with st.form("approval_form"):
        action = st.text_input("Action to Review:", "Approve Production Deployment of DevOps RAG Pipeline v1")
        reviewer = st.text_input("Reviewer Name:", "QA_Engineer_Alex")
        decision = st.radio("Decision:", ["Approve", "Reject"])
        comments = st.text_area("Audit Comments / Evidence:", "All 22 Pytest tests passed, zero security leaks, and Quality Gate passed.")
        submitted = st.form_submit_button("Submit Audit Record")

        if submitted:
            approved = decision == "Approve"
            log_human_approval(action=action, approved=approved, reviewer=reviewer, comments=comments)
            st.success(f"Audit record logged successfully: {reviewer} -> {decision}!")
            st.rerun()

    st.divider()
    st.subheader("Permanent Audit Trail")
    audit_path = Path(AUDIT_LOG_PATH)
    if audit_path.exists():
        try:
            with open(audit_path, "r", encoding="utf-8") as f:
                logs = json.load(f)
            st.table(logs)
        except Exception:
            st.write("Audit log is currently empty.")
    else:
        st.write("No audit entries recorded yet.")
