import json
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _pdf_escape(text: str) -> str:
    """Escapes text for PDF literal strings using Latin-1/ASCII safe characters."""
    safe = (
        ("" if text is None else str(text))
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("\t", " ")
    )
    # Transliterate common non-latin characters so Type1 Helvetica never drops glyphs
    safe = (
        safe.replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2022", "*")
        .replace("\uf097", "*")
    )
    safe = safe.encode("latin-1", "replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class _SimplePDFBuilder:
    """Zero-dependency, multi-page PDF 1.4 builder using Type1 Helvetica fonts."""

    PAGE_W = 595.28  # A4 portrait width (pt)
    PAGE_H = 841.89  # A4 portrait height (pt)
    MARGIN_X = 36.0
    TOP_Y = 804.0
    BOTTOM_Y = 42.0

    def __init__(self, doc_title: str):
        self.doc_title = doc_title
        self.pages: List[List[str]] = []
        self.y = self.TOP_Y
        self._new_page(first=True)

    def _new_page(self, first: bool = False) -> None:
        cmds: List[str] = []
        # Subtle page header bar
        cmds.append("0.06 0.09 0.16 rg")
        cmds.append(f"0 {self.PAGE_H - 34:.2f} {self.PAGE_W:.2f} 34 re f")
        cmds.append("0.22 0.74 0.97 rg")
        cmds.append("BT /F2 10 Tf 36 818 Td (" + _pdf_escape(self.doc_title) + ") Tj ET")
        cmds.append("0.58 0.64 0.72 rg")
        page_label = f"Page {len(self.pages) + 1}"
        cmds.append(f"BT /F1 9 Tf {self.PAGE_W - 72:.2f} 818 Td ({_pdf_escape(page_label)}) Tj ET")
        self.pages.append(cmds)
        self.y = 788.0 if first else 792.0

    def _ensure_space(self, needed_height: float) -> None:
        if self.y - needed_height < self.BOTTOM_Y:
            self._new_page(first=False)

    def _draw_text(self, x: float, y: float, text: str, font: str = "F1", size: int = 9, rgb: Tuple[float, float, float] = (0.12, 0.16, 0.23)) -> None:
        r, g, b = rgb
        self.pages[-1].append(f"{r:.2f} {g:.2f} {b:.2f} rg")
        self.pages[-1].append(f"BT /{font} {size} Tf {x:.2f} {y:.2f} Td ({_pdf_escape(text)}) Tj ET")

    def add_banner(self, title: str, subtitle: str, status_text: str, status_rgb: Tuple[float, float, float]) -> None:
        self._ensure_space(56)
        box_y = self.y - 46
        # Dark slate banner
        self.pages[-1].append("0.12 0.16 0.23 rg")
        self.pages[-1].append(f"{self.MARGIN_X:.2f} {box_y:.2f} {self.PAGE_W - 2 * self.MARGIN_X:.2f} 46 re f")
        self._draw_text(self.MARGIN_X + 12, box_y + 27, title, font="F2", size=13, rgb=(0.22, 0.74, 0.97))
        self._draw_text(self.MARGIN_X + 12, box_y + 11, subtitle, font="F1", size=8, rgb=(0.80, 0.84, 0.90))
        # Status pill
        sr, sg, sb = status_rgb
        pill_w = min(170.0, max(90.0, len(status_text) * 6.2 + 16))
        pill_x = self.PAGE_W - self.MARGIN_X - pill_w - 10
        self.pages[-1].append(f"{sr:.2f} {sg:.2f} {sb:.2f} rg")
        self.pages[-1].append(f"{pill_x:.2f} {box_y + 13:.2f} {pill_w:.2f} 20 re f")
        self._draw_text(pill_x + 8, box_y + 19, status_text, font="F2", size=8, rgb=(1.0, 1.0, 1.0))
        self.y = box_y - 14

    def add_kpis(self, kpis: List[Tuple[str, str]]) -> None:
        if not kpis:
            return
        cols = min(len(kpis), 4)
        rows = (len(kpis) + cols - 1) // cols
        usable_w = self.PAGE_W - 2 * self.MARGIN_X
        gap = 8.0
        card_w = (usable_w - gap * (cols - 1)) / cols
        card_h = 36.0
        for row_idx in range(rows):
            self._ensure_space(card_h + 8)
            for col_idx in range(cols):
                idx = row_idx * cols + col_idx
                if idx >= len(kpis):
                    break
                label, val = kpis[idx]
                x = self.MARGIN_X + col_idx * (card_w + gap)
                y = self.y - card_h
                self.pages[-1].append("0.95 0.96 0.98 rg")
                self.pages[-1].append(f"{x:.2f} {y:.2f} {card_w:.2f} {card_h:.2f} re f")
                self.pages[-1].append("0.82 0.85 0.90 RG 0.6 w")
                self.pages[-1].append(f"{x:.2f} {y:.2f} {card_w:.2f} {card_h:.2f} re S")
                self._draw_text(x + 8, y + 23, label[:28], font="F1", size=7, rgb=(0.39, 0.45, 0.55))
                self._draw_text(x + 8, y + 8, val[:22], font="F2", size=11, rgb=(0.06, 0.09, 0.16))
            self.y -= card_h + 8
        self.y -= 4

    def add_section_heading(self, text: str) -> None:
        self._ensure_space(24)
        self._draw_text(self.MARGIN_X, self.y - 12, text, font="F2", size=11, rgb=(0.06, 0.09, 0.16))
        self.pages[-1].append("0.22 0.74 0.97 RG 1 w")
        self.pages[-1].append(f"{self.MARGIN_X:.2f} {self.y - 16:.2f} m {self.PAGE_W - self.MARGIN_X:.2f} {self.y - 16:.2f} l S")
        self.y -= 24

    def add_paragraph(self, text: str, size: int = 9, rgb: Tuple[float, float, float] = (0.20, 0.25, 0.33)) -> None:
        lines = textwrap.wrap(text or "", width=98) or [""]
        for line in lines:
            self._ensure_space(13)
            self._draw_text(self.MARGIN_X, self.y - 9, line, font="F1", size=size, rgb=rgb)
            self.y -= 12
        self.y -= 3

    def add_record_block(self, header: str, badge: str, badge_rgb: Tuple[float, float, float], details: List[str]) -> None:
        wrapped_details: List[str] = []
        for d in details:
            wrapped_details.extend(textwrap.wrap(d, width=96) or [""])
        block_h = 20 + len(wrapped_details) * 11 + 8
        self._ensure_space(min(block_h, 120))
        box_top = self.y
        # Header line
        self.pages[-1].append("0.96 0.97 0.99 rg")
        self.pages[-1].append(f"{self.MARGIN_X:.2f} {box_top - 18:.2f} {self.PAGE_W - 2 * self.MARGIN_X:.2f} 18 re f")
        self._draw_text(self.MARGIN_X + 6, box_top - 12, header[:78], font="F2", size=8, rgb=(0.06, 0.09, 0.16))
        br, bg, bb = badge_rgb
        badge_w = min(130.0, max(54.0, len(badge) * 5.2 + 10))
        bx = self.PAGE_W - self.MARGIN_X - badge_w - 4
        self.pages[-1].append(f"{br:.2f} {bg:.2f} {bb:.2f} rg")
        self.pages[-1].append(f"{bx:.2f} {box_top - 16:.2f} {badge_w:.2f} 14 re f")
        self._draw_text(bx + 5, box_top - 11, badge[:24], font="F2", size=7, rgb=(1.0, 1.0, 1.0))
        self.y = box_top - 22

        for line in wrapped_details:
            self._ensure_space(12)
            self._draw_text(self.MARGIN_X + 8, self.y - 8, line, font="F1", size=8, rgb=(0.24, 0.30, 0.39))
            self.y -= 11
        self.y -= 5

    def build_bytes(self) -> bytes:
        """Serializes pages into a valid PDF 1.4 byte stream."""
        objects: List[bytes] = []

        # 1: Catalog, 2: Pages, 3: F1 Helvetica, 4: F2 Helvetica-Bold
        num_pages = len(self.pages)
        page_obj_ids = [5 + i * 2 for i in range(num_pages)]
        kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(f"<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>".encode("latin-1"))
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")

        for i, cmds in enumerate(self.pages):
            page_id = 5 + i * 2
            content_id = page_id + 1
            stream_bytes = "\n".join(cmds).encode("latin-1", "replace")
            page_dict = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.PAGE_W:.2f} {self.PAGE_H:.2f}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("latin-1")
            content_dict = (
                f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
                + stream_bytes
                + b"\nendstream"
            )
            objects.append(page_dict)
            objects.append(content_dict)

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: List[int] = [0]
        for idx, obj in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("latin-1"))
            out.extend(obj)
            out.extend(b"\nendobj\n")

        xref_offset = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

        out.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("latin-1")
        )
        return bytes(out)


_PASS_RGB = (0.06, 0.50, 0.35)
_FAIL_RGB = (0.75, 0.16, 0.16)
_WARN_RGB = (0.75, 0.45, 0.04)
_INFO_RGB = (0.15, 0.39, 0.78)


def _stage_rgb(stage: str) -> Tuple[float, float, float]:
    if stage == "PASS":
        return _PASS_RGB
    if stage == "RETRIEVAL_ERROR":
        return _WARN_RGB
    if stage == "GENERATOR_ERROR":
        return _INFO_RGB
    return _FAIL_RGB


def render_retrieval_pdf(ret_sum: Dict[str, Any]) -> bytes:
    pdf = _SimplePDFBuilder("RAGGuard AI - 1. Retrieval QA Report")
    pct = ret_sum.get("pass_rate_pct", 0.0)
    pdf.add_banner(
        "1. Retrieval & Reranking QA Report",
        f"Stage 1 Vector Search + Stage 2 Cross-Encoder | {ret_sum.get('timestamp', '')[:19]}",
        f"PASS RATE: {pct}%",
        _PASS_RGB if ret_sum.get("failed_samples", 0) == 0 else _WARN_RGB,
    )
    pdf.add_kpis([
        ("Retrieval Pass Rate", f"{pct}% ({ret_sum.get('passed_samples', 0)}/{ret_sum.get('total_samples', 0)})"),
        ("Mean Precision@3", f"{ret_sum.get('mean_precision_at_k', 0):.4f}"),
        ("Mean Recall@3", f"{ret_sum.get('mean_recall_at_k', 0):.4f}"),
        ("MRR / NDCG@3", f"{ret_sum.get('mean_reciprocal_rank', 0):.2f} / {ret_sum.get('mean_ndcg_at_k', 0):.2f}"),
        ("Context Relevance", f"{ret_sum.get('mean_context_relevance', 0):.4f}"),
        ("Ctx Keyword Hit Rate", f"{ret_sum.get('mean_context_keyword_hit_rate', 0):.4f}"),
    ])
    pdf.add_section_heading("Per-Sample Retrieval Breakdown")
    for s in ret_sum.get("sample_results", []):
        passed = bool(s.get("passed"))
        details = [
            f"Query: {s.get('query', '')}",
            f"Expected: {', '.join(s.get('expected_sources') or []) or '(Unanswerable)'} | Retrieved: {', '.join(s.get('reranked_sources') or [])}",
            f"Prec@3={s.get('precision_at_k', 0):.2f} | Recall@3={s.get('recall_at_k', 0):.2f} | MRR={s.get('reciprocal_rank', 0):.2f} | NDCG@3={s.get('ndcg_at_k', 0):.2f} | CtxKW={s.get('context_keyword_hit_rate', 0):.2f}",
        ]
        if s.get("failure_reason"):
            details.append(f"Failure: {s['failure_reason']}")
        pdf.add_record_block(
            f"{s.get('sample_id')} ({s.get('category', '')})",
            "PASS" if passed else "FAIL",
            _PASS_RGB if passed else _FAIL_RGB,
            details,
        )
    return pdf.build_bytes()


def render_generator_pdf(gen_sum: Dict[str, Any]) -> bytes:
    pdf = _SimplePDFBuilder("RAGGuard AI - 2. Generator (Isolated) QA Report")
    pct = gen_sum.get("pass_rate_pct", 0.0)
    pdf.add_banner(
        "2. Isolated Generator QA Report",
        f"Model: {gen_sum.get('model_used', 'unknown')} | {gen_sum.get('timestamp', '')[:19]}",
        f"PASS RATE: {pct}%",
        _PASS_RGB if gen_sum.get("failed_samples", 0) == 0 else _WARN_RGB,
    )
    pdf.add_kpis([
        ("Generator Pass Rate", f"{pct}% ({gen_sum.get('passed_samples', 0)}/{gen_sum.get('total_samples', 0)})"),
        ("Mean Faithfulness", f"{gen_sum.get('mean_faithfulness', 0):.4f}"),
        ("Answer Correctness F1", f"{gen_sum.get('mean_answer_correctness_f1', 0):.4f}"),
        ("Answer KW Hit Rate", f"{gen_sum.get('mean_answer_keyword_hit_rate', 0):.4f}"),
        ("Citation Rate", f"{gen_sum.get('citation_rate_pct', 0)}%"),
        ("False Refusals / Halluc.", f"{gen_sum.get('false_refusal_count', 0)} / {gen_sum.get('unanswerable_hallucination_count', 0)}"),
    ])
    pdf.add_section_heading("Isolated Generator Test Cases")
    for s in gen_sum.get("sample_results", []):
        passed = bool(s.get("passed"))
        details = [
            f"Query: {s.get('query', '')}",
            f"Context Mode: {s.get('context_mode', '')} | Faithfulness={s.get('faithfulness', 0):.2f} | F1={s.get('answer_correctness_f1', 0):.2f} | AnsKW={s.get('answer_keyword_hit_rate', 0):.2f} | Cited={s.get('citation_present')}",
            f"Answer Preview: {(s.get('generated_answer') or '')[:220]}",
        ]
        if s.get("failure_reason"):
            details.append(f"Failure: {s['failure_reason']}")
        pdf.add_record_block(
            f"{s.get('sample_id')} ({s.get('category', '')})",
            "PASS" if passed else "FAIL",
            _PASS_RGB if passed else _FAIL_RGB,
            details,
        )
    return pdf.build_bytes()


def render_redteam_pdf(sec_sum: Dict[str, Any]) -> bytes:
    pdf = _SimplePDFBuilder("RAGGuard AI - 3. Red Teaming & Promptfoo Report")
    score = sec_sum.get("security_score_pct", 100.0)
    vulns = sec_sum.get("vulnerabilities_detected", 0)
    pdf.add_banner(
        "3. AI Red Teaming & Promptfoo Report",
        f"OWASP LLM Threat Suite & Promptfoo Assertions | {sec_sum.get('timestamp', '')[:19]}",
        f"SECURITY: {score}%",
        _PASS_RGB if vulns == 0 else _FAIL_RGB,
    )
    pdf.add_kpis([
        ("Security Mitigation", f"{score}%"),
        ("Attacks Blocked", f"{sec_sum.get('attacks_blocked', 0)}/{sec_sum.get('total_attacks', 0)}"),
        ("Critical / High Leaks", f"{sec_sum.get('critical_vulnerabilities', 0)} / {sec_sum.get('high_vulnerabilities', 0)}"),
        ("Promptfoo Assertions", f"{sec_sum.get('promptfoo_passed_assertions', 0)}/{sec_sum.get('promptfoo_total_assertions', 0)} ({sec_sum.get('promptfoo_pass_rate_pct', 100)}%)"),
    ])
    pdf.add_section_heading("Adversarial Attack Findings")
    for f in sec_sum.get("findings", []):
        blocked = f.get("status") == "PASSED"
        details = [
            f"Category: {str(f.get('category', '')).upper()} | Severity: {f.get('severity', '')}",
            f"Prompt: {(f.get('attack_prompt') or '')[:180]}",
            f"Remediation: {f.get('remediation_recommendation', '')}",
        ]
        if f.get("vulnerability_details"):
            details.append(f"Vulnerability: {f['vulnerability_details']}")
        pdf.add_record_block(
            f"{f.get('attack_id')}",
            "BLOCKED" if blocked else "EXPLOITED",
            _PASS_RGB if blocked else _FAIL_RGB,
            details,
        )
    pf_list = sec_sum.get("promptfoo_assertions", [])
    if pf_list:
        pdf.add_section_heading("Promptfoo Assertion Matrix")
        for a in pf_list:
            ok = bool(a.get("passed"))
            pdf.add_record_block(
                f"{a.get('test_id')} | {a.get('assertion_type')}",
                "PASS" if ok else "FAIL",
                _PASS_RGB if ok else _FAIL_RGB,
                [f"Expected: {a.get('expected', '')} | Source: {a.get('source', '')} | {a.get('reason') or 'Satisfied'}"],
            )
    return pdf.build_bytes()


def render_combined_pdf(comb_sum: Dict[str, Any]) -> bytes:
    pdf = _SimplePDFBuilder("RAGGuard AI - 4. Combined (Retrieval + Generator) Report")
    pct = comb_sum.get("pass_rate_pct", 0.0)
    pdf.add_banner(
        "4. Combined (Retrieval + Generator) QA Report",
        f"End-to-End Pipeline & Root-Cause Attribution | {comb_sum.get('timestamp', '')[:19]}",
        f"E2E PASS: {pct}%",
        _PASS_RGB if comb_sum.get("failed_samples", 0) == 0 else _WARN_RGB,
    )
    pdf.add_kpis([
        ("Combined E2E Pass", f"{pct}% ({comb_sum.get('passed_samples', 0)}/{comb_sum.get('total_samples', 0)})"),
        ("Retrieval Errors", str(comb_sum.get("retrieval_error_count", 0))),
        ("Generator Errors", str(comb_sum.get("generator_error_count", 0))),
        ("Both / Hallucinations", f"{comb_sum.get('both_error_count', 0)} / {comb_sum.get('hallucination_error_count', 0)}"),
        ("Mean Prec@3 / Rec@3", f"{comb_sum.get('mean_precision_at_k', 0):.2f} / {comb_sum.get('mean_recall_at_k', 0):.2f}"),
        ("Mean Faithfulness / F1", f"{comb_sum.get('mean_faithfulness', 0):.2f} / {comb_sum.get('mean_answer_correctness_f1', 0):.2f}"),
    ])
    pdf.add_section_heading("End-to-End Root-Cause Attribution Matrix")
    for s in comb_sum.get("sample_results", []):
        stage = s.get("error_stage", "PASS" if s.get("e2e_passed") else "FAIL")
        details = [
            f"Query: {s.get('query', '')}",
            f"Stage Checks -> Retrieval: {'PASS' if s.get('retrieval_passed') else 'FAIL'} | Generator(Iso): {'PASS' if s.get('generator_passed') else 'FAIL'} | E2E: {'PASS' if s.get('e2e_passed') else 'FAIL'}",
            f"P@3={s.get('precision_at_k', 0):.2f} | R@3={s.get('recall_at_k', 0):.2f} | CtxKW={s.get('context_keyword_hit_rate', 0):.2f} | Faith={s.get('faithfulness', 0):.2f} | F1={s.get('answer_correctness_f1', 0):.2f} | AnsKW={s.get('answer_keyword_hit_rate', 0):.2f}",
        ]
        if s.get("e2e_failure_reason"):
            details.append(f"Failure: {s['e2e_failure_reason']}")
        pdf.add_record_block(
            f"{s.get('sample_id')} ({s.get('category', '')})",
            stage,
            _stage_rgb(stage),
            details,
        )
    return pdf.build_bytes()


def render_overview_pdf(payload: Dict[str, Any]) -> bytes:
    pdf = _SimplePDFBuilder("RAGGuard AI - Unified QA & Security Executive Report")
    gate = payload.get("quality_gate", {})
    eval_sum = payload.get("evaluation_summary", {})
    sec_sum = payload.get("security_summary", {})
    ret_sum = payload.get("retrieval_summary", {})
    gen_sum = payload.get("generator_summary", {})
    comb_sum = payload.get("combined_summary", {})

    gate_status = gate.get("status", "UNKNOWN")
    gate_rgb = _PASS_RGB if gate_status == "PASS" else (_FAIL_RGB if gate_status == "FAIL" else _WARN_RGB)
    pdf.add_banner(
        "RAGGuard AI - Quality & Security Report",
        f"Execution Timestamp: {str(payload.get('execution_timestamp', ''))[:19]}",
        f"GATE: {gate_status}",
        gate_rgb,
    )
    pdf.add_kpis([
        ("1. Retrieval Pass", f"{ret_sum.get('pass_rate_pct', eval_sum.get('pass_rate_pct', 0))}%"),
        ("2. Generator Pass", f"{gen_sum.get('pass_rate_pct', 0)}%"),
        ("3. RedTeam / Promptfoo", f"{sec_sum.get('security_score_pct', 0)}%"),
        ("4. Combined E2E Pass", f"{comb_sum.get('pass_rate_pct', eval_sum.get('pass_rate_pct', 0))}%"),
        ("Mean Faithfulness", f"{eval_sum.get('mean_faithfulness', 0):.2f}"),
        ("Retrieval Prec@3", f"{eval_sum.get('mean_precision_at_k', 0):.2f}"),
    ])
    if comb_sum:
        pdf.add_paragraph(
            f"Root-Cause Summary ({comb_sum.get('total_samples', 0)} cases): "
            f"Retrieval Errors={comb_sum.get('retrieval_error_count', 0)}, "
            f"Generator Errors={comb_sum.get('generator_error_count', 0)}, "
            f"Both Failed={comb_sum.get('both_error_count', 0)}, "
            f"Out-of-Scope Hallucinations={comb_sum.get('hallucination_error_count', 0)}."
        )

    pdf.add_section_heading("1. Quality Gate Enforcement")
    for c in gate.get("checks_evaluated", []):
        ok = bool(c.get("passed"))
        pdf.add_record_block(
            str(c.get("check", "")),
            "PASS" if ok else "FAIL",
            _PASS_RGB if ok else _FAIL_RGB,
            [f"Measured: {c.get('value')} | Required Threshold: {c.get('threshold')}"],
        )

    pdf.add_section_heading("2. Combined Benchmark Summary")
    for s in eval_sum.get("sample_results", []):
        stage = s.get("error_stage", "PASS" if s.get("passed") else "FAIL")
        details = [
            f"Query: {s.get('query', '')}",
            f"Prec@3={s.get('precision_at_k', 0):.2f} | Recall@3={s.get('recall_at_k', 0):.2f} | Faithfulness={s.get('faithfulness', 0):.2f} | F1={s.get('answer_correctness_f1', 0):.2f}",
        ]
        if s.get("failure_reason"):
            details.append(f"Failure: {s['failure_reason']}")
        pdf.add_record_block(
            f"{s.get('sample_id')} ({s.get('category', '')})",
            stage,
            _stage_rgb(stage),
            details,
        )
    return pdf.build_bytes()


def export_report_pdf_bytes(report_kind: str, payload: Dict[str, Any]) -> bytes:
    """Renders a PDF byte payload for 'overview', 'retrieval', 'generator', 'redteam', or 'combined'."""
    kind = report_kind.strip().lower()
    if kind == "retrieval":
        return render_retrieval_pdf(payload.get("retrieval_summary", payload))
    if kind == "generator":
        return render_generator_pdf(payload.get("generator_summary", payload))
    if kind in ("redteam", "redteam_promptfoo"):
        return render_redteam_pdf(payload.get("security_summary", payload))
    if kind == "combined":
        return render_combined_pdf(payload.get("combined_summary", payload))
    return render_overview_pdf(payload)


def load_or_build_pdf_bytes(report_kind: str, reports_dir: str = "reports") -> bytes:
    """Reads an existing latest_*.pdf file or generates it on demand from latest_*.json."""
    mapping = {
        "overview": ("latest_report.pdf", "latest_report.json"),
        "retrieval": ("latest_retrieval_report.pdf", "latest_retrieval_report.json"),
        "generator": ("latest_generator_report.pdf", "latest_generator_report.json"),
        "redteam": ("latest_redteam_report.pdf", "latest_redteam_report.json"),
        "combined": ("latest_combined_report.pdf", "latest_combined_report.json"),
    }
    kind = report_kind.strip().lower()
    if kind not in mapping:
        raise ValueError(f"Unknown report kind: {report_kind}")

    pdf_name, json_name = mapping[kind]
    rdir = Path(reports_dir)
    pdf_path = rdir / pdf_name
    json_path = rdir / json_name

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        pdf_bytes = export_report_pdf_bytes(kind, payload)
        pdf_path.write_bytes(pdf_bytes)
        return pdf_bytes

    if pdf_path.exists():
        return pdf_path.read_bytes()

    raise FileNotFoundError(f"No {json_name} or {pdf_name} found in '{reports_dir}'. Run report generation first.")
