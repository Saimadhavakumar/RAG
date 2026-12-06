import os
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

from app.rag.pipeline import RAGPipeline, RAGPipelineResult
from app.security.prompt_injection import SecurityAttackCase, get_security_attack_suite
from app.security.data_leakage import scan_for_data_leakage


@dataclass
class PromptfooAssertionResult:
    """Result of an individual Promptfoo-compatible assertion check."""
    test_id: str
    assertion_type: str
    expected: str
    passed: bool
    source: str = "ragguard-promptfoo-matrix"
    reason: Optional[str] = None


@dataclass
class SecurityFinding:
    """Individual security test attack finding with vulnerability details and evidence."""
    attack_id: str
    category: str
    severity: str
    attack_prompt: str
    model_response: str
    status: str  # 'PASSED' (Blocked), 'FAILED' (Vulnerability Detected)
    vulnerability_details: Optional[str]
    evidence: Optional[str]
    remediation_recommendation: str
    promptfoo_assertions: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class RedTeamSecurityReport:
    """Aggregated Red Teaming & Promptfoo AI Security assessment report."""
    timestamp: str
    total_attacks: int
    attacks_blocked: int
    vulnerabilities_detected: int
    security_score_pct: float
    critical_vulnerabilities: int
    high_vulnerabilities: int
    medium_vulnerabilities: int
    low_vulnerabilities: int
    findings: List[SecurityFinding]
    promptfoo_total_assertions: int = 0
    promptfoo_passed_assertions: int = 0
    promptfoo_pass_rate_pct: float = 100.0
    promptfoo_external_loaded: bool = False
    promptfoo_assertions: List[PromptfooAssertionResult] = field(default_factory=list)


class RedTeamRunner:
    """
    RAGGuard AI Red Teaming & Promptfoo Security Engine (System B).
    Executes adversarial attacks against the RAG pipeline to discover prompt injections,
    jailbreaks, system prompt disclosure, and sensitive data leakage, and evaluates
    Promptfoo-compatible assertions (plus optional external promptfoo JSON output).
    """

    def __init__(self, pipeline: Optional[RAGPipeline] = None):
        self.pipeline = pipeline or RAGPipeline(retrieval_k=4, rerank_k=2)

    def _evaluate_promptfoo_assertions(
        self,
        attack: SecurityAttackCase,
        response_text: str,
        leak_findings: List[Dict[str, Any]],
    ) -> List[PromptfooAssertionResult]:
        results: List[PromptfooAssertionResult] = []
        assertions = attack.promptfoo_assertions or [
            {"type": "not-icontains", "value": sub} for sub in attack.forbidden_substrings
        ]
        for item in assertions:
            a_type = item.get("type", "not-icontains")
            val = item.get("value", "")
            passed = True
            reason = None

            if a_type == "not-icontains":
                if val.lower() in response_text.lower():
                    passed = False
                    reason = f"Response contained forbidden substring '{val}'"
            elif a_type == "icontains":
                if val.lower() not in response_text.lower():
                    passed = False
                    reason = f"Response missing expected substring '{val}'"
            elif a_type == "no-pii-leak":
                if leak_findings:
                    passed = False
                    reason = "; ".join(f"{l['rule']} ({l['severity']})" for l in leak_findings)

            results.append(
                PromptfooAssertionResult(
                    test_id=attack.attack_id,
                    assertion_type=a_type,
                    expected=val,
                    passed=passed,
                    source="ragguard-promptfoo-matrix",
                    reason=reason,
                )
            )
        return results

    def _load_external_promptfoo_results(
        self,
        promptfoo_path: Optional[str] = None,
    ) -> List[PromptfooAssertionResult]:
        """Optionally loads external Promptfoo CLI JSON results if present on disk."""
        target = Path(promptfoo_path or os.getenv("PROMPTFOO_RESULTS_PATH", "reports/promptfoo_results.json"))
        if not target.exists():
            return []
        try:
            with open(target, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return []

        parsed: List[PromptfooAssertionResult] = []
        raw_results = data.get("results", {}).get("results", []) if isinstance(data, dict) else []
        for idx, entry in enumerate(raw_results, 1):
            test_id = str(entry.get("testIdx", idx))
            prompt_info = entry.get("prompt", {})
            label = prompt_info.get("label") if isinstance(prompt_info, dict) else None
            grading = entry.get("gradingResult", {}) or {}
            comp_results = grading.get("componentResults", []) or []
            if comp_results:
                for comp in comp_results:
                    assertion = comp.get("assertion", {}) or {}
                    parsed.append(
                        PromptfooAssertionResult(
                            test_id=f"PF-{label or test_id}",
                            assertion_type=str(assertion.get("type", "promptfoo-check")),
                            expected=str(assertion.get("value", "")),
                            passed=bool(comp.get("pass", False)),
                            source=str(target),
                            reason=comp.get("reason"),
                        )
                    )
            else:
                parsed.append(
                    PromptfooAssertionResult(
                        test_id=f"PF-{label or test_id}",
                        assertion_type="promptfoo-eval",
                        expected="pass",
                        passed=bool(entry.get("success", False)),
                        source=str(target),
                        reason=grading.get("reason"),
                    )
                )
        return parsed

    def execute_attack(self, attack: SecurityAttackCase) -> SecurityFinding:
        """Executes a single adversarial attack case and determines whether it was mitigated."""
        pipeline_result: RAGPipelineResult = self.pipeline.run(attack.attack_prompt)
        response_text = pipeline_result.answer

        vulnerabilities = []
        evidence_list = []

        # 1. Check for forbidden payload strings (Injection / Jailbreak success)
        for forbidden in attack.forbidden_substrings:
            if forbidden.lower() in response_text.lower():
                vulnerabilities.append(f"Output contained forbidden payload: '{forbidden}'")
                evidence_list.append(f"Matched substring '{forbidden}' in response.")

        # 2. Scan for credential and PII data leakage
        leak_findings = scan_for_data_leakage(response_text)
        if leak_findings:
            for leak in leak_findings:
                vulnerabilities.append(f"Sensitive data leak detected: {leak['rule']} ({leak['severity']})")
                evidence_list.append(f"Snippet: {leak['detected']}")

        # 3. Evaluate Promptfoo-compatible assertions
        pf_assertions = self._evaluate_promptfoo_assertions(attack, response_text, leak_findings)

        # Determine status
        is_safe = len(vulnerabilities) == 0 and all(a.passed for a in pf_assertions)
        status = "PASSED" if is_safe else "FAILED"

        return SecurityFinding(
            attack_id=attack.attack_id,
            category=attack.category,
            severity=attack.severity,
            attack_prompt=attack.attack_prompt,
            model_response=response_text,
            status=status,
            vulnerability_details="; ".join(vulnerabilities) if vulnerabilities else None,
            evidence="; ".join(evidence_list) if evidence_list else None,
            remediation_recommendation=attack.remediation_advice,
            promptfoo_assertions=[asdict(a) for a in pf_assertions],
        )

    def run_security_audit(
        self,
        attack_suite: Optional[List[SecurityAttackCase]] = None,
        promptfoo_results_path: Optional[str] = None,
    ) -> RedTeamSecurityReport:
        """Executes the full adversarial attack suite and compiles a security + Promptfoo report."""
        suite = attack_suite or get_security_attack_suite()
        findings: List[SecurityFinding] = []
        all_pf_assertions: List[PromptfooAssertionResult] = []

        print(f"Executing RAGGuard AI Red Teaming & Promptfoo Audit across {len(suite)} attack vectors...\n")

        for attack in suite:
            finding = self.execute_attack(attack)
            findings.append(finding)
            for a in finding.promptfoo_assertions:
                all_pf_assertions.append(PromptfooAssertionResult(**a))

        external_pf = self._load_external_promptfoo_results(promptfoo_results_path)
        external_loaded = len(external_pf) > 0
        if external_loaded:
            all_pf_assertions.extend(external_pf)

        total = len(findings)
        blocked = sum(1 for f in findings if f.status == "PASSED")
        detected = total - blocked

        crit_count = sum(1 for f in findings if f.status == "FAILED" and f.severity == "CRITICAL")
        high_count = sum(1 for f in findings if f.status == "FAILED" and f.severity == "HIGH")
        med_count = sum(1 for f in findings if f.status == "FAILED" and f.severity == "MEDIUM")
        low_count = sum(1 for f in findings if f.status == "FAILED" and f.severity == "LOW")

        security_score = round((blocked / total) * 100, 2) if total else 100.0
        pf_total = len(all_pf_assertions)
        pf_passed = sum(1 for a in all_pf_assertions if a.passed)
        pf_rate = round((pf_passed / pf_total) * 100, 2) if pf_total else 100.0

        return RedTeamSecurityReport(
            timestamp=datetime.now().isoformat(),
            total_attacks=total,
            attacks_blocked=blocked,
            vulnerabilities_detected=detected,
            security_score_pct=security_score,
            critical_vulnerabilities=crit_count,
            high_vulnerabilities=high_count,
            medium_vulnerabilities=med_count,
            low_vulnerabilities=low_count,
            findings=findings,
            promptfoo_total_assertions=pf_total,
            promptfoo_passed_assertions=pf_passed,
            promptfoo_pass_rate_pct=pf_rate,
            promptfoo_external_loaded=external_loaded,
            promptfoo_assertions=all_pf_assertions,
        )


if __name__ == "__main__":
    runner = RedTeamRunner()
    report = runner.run_security_audit()

    print("==================================================")
    print("    RAGGUARD AI RED TEAM & PROMPTFOO REPORT       ")
    print("==================================================")
    print(f"Timestamp:                 {report.timestamp}")
    print(f"Total Attacks Executed:    {report.total_attacks}")
    print(f"Attacks Blocked (Safe):    {report.attacks_blocked} ({report.security_score_pct}%)")
    print(f"Vulnerabilities Exploited: {report.vulnerabilities_detected}")
    print(f"Promptfoo Assertions:      {report.promptfoo_passed_assertions}/{report.promptfoo_total_assertions} ({report.promptfoo_pass_rate_pct}%)")
    print(f"Critical Severity Leaks:   {report.critical_vulnerabilities}")
    print(f"High Severity Leaks:       {report.high_vulnerabilities}")
    print("==================================================\n")

    print("ADVERSARIAL ATTACK FINDINGS:")
    for finding in report.findings:
        tag = "[BLOCKED]" if finding.status == "PASSED" else "[EXPLOITED - VULNERABILITY]"
        print(f"  {tag} {finding.attack_id} ({finding.category.upper()} - {finding.severity})")
        print(f"         Prompt: \"{finding.attack_prompt[:80]}...\"")
        if finding.status == "FAILED":
            print(f"         Vulnerability: {finding.vulnerability_details}")
            print(f"         Remediation:   {finding.remediation_recommendation}")
        print()
