import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from app.rag.pipeline import RAGPipeline, RAGPipelineResult
from app.rag.reranker import RerankedChunk
from app.evaluation.dataset import EvalSample, get_default_eval_dataset
from app.evaluation.metrics import (
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_reciprocal_rank,
    calculate_ndcg_at_k,
    calculate_faithfulness,
    calculate_answer_correctness,
    calculate_context_relevance,
    calculate_keyword_hit_rate,
    is_refusal_response,
    has_source_citation,
)


@dataclass
class SampleEvaluationResult:
    """Individual test case evaluation output with metric scores and failure evidence."""
    sample_id: str
    query: str
    category: str
    is_answerable: bool
    generated_answer: str
    ground_truth_answer: str
    retrieved_sources: List[str]
    expected_sources: List[str]
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    context_relevance: float
    faithfulness: float
    answer_correctness_f1: float
    unsupported_claims: List[str]
    passed: bool
    failure_reason: Optional[str] = None
    context_keyword_hit_rate: float = 1.0
    answer_keyword_hit_rate: float = 1.0
    error_stage: str = "PASS"


@dataclass
class EvaluationReport:
    """Aggregated evaluation summary containing overall QA scores and sample breakdowns."""
    timestamp: str
    total_samples: int
    passed_samples: int
    failed_samples: int
    pass_rate_pct: float
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_reciprocal_rank: float
    mean_ndcg_at_k: float
    mean_faithfulness: float
    mean_answer_correctness_f1: float
    mean_context_relevance: float
    sample_results: List[SampleEvaluationResult]


@dataclass
class RetrievalSampleResult:
    """Isolated Retrieval (Vector Search + Cross-Encoder Reranking) QA result."""
    sample_id: str
    query: str
    category: str
    is_answerable: bool
    expected_sources: List[str]
    initial_sources: List[str]
    reranked_sources: List[str]
    retrieved_pages: List[int]
    top_vector_distance: Optional[float]
    top_rerank_score: Optional[float]
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    context_relevance: float
    context_keyword_hit_rate: float
    missing_keywords: List[str]
    passed: bool
    failure_reason: Optional[str] = None


@dataclass
class RetrievalEvaluationReport:
    """Dedicated Retrieval QA Report summarizing Stage 1 + Stage 2 retrieval health."""
    timestamp: str
    total_samples: int
    answerable_samples: int
    passed_samples: int
    failed_samples: int
    pass_rate_pct: float
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_reciprocal_rank: float
    mean_ndcg_at_k: float
    mean_context_relevance: float
    mean_context_keyword_hit_rate: float
    sample_results: List[RetrievalSampleResult]


@dataclass
class GeneratorSampleResult:
    """Isolated Generator QA result tested on clean/oracle or distractor context."""
    sample_id: str
    query: str
    category: str
    is_answerable: bool
    context_mode: str  # 'oracle_context', 'retrieved_filtered', 'distractor_context', 'empty_context'
    generated_answer: str
    ground_truth_answer: str
    faithfulness: float
    answer_correctness_f1: float
    answer_keyword_hit_rate: float
    missing_keywords: List[str]
    citation_present: bool
    is_refusal: bool
    false_refusal: bool
    hallucinated_on_unanswerable: bool
    unsupported_claims: List[str]
    latency_seconds: float
    passed: bool
    failure_reason: Optional[str] = None


@dataclass
class GeneratorEvaluationReport:
    """Dedicated Generator QA Report summarizing isolated LLM synthesis quality."""
    timestamp: str
    model_used: str
    total_samples: int
    passed_samples: int
    failed_samples: int
    pass_rate_pct: float
    mean_faithfulness: float
    mean_answer_correctness_f1: float
    mean_answer_keyword_hit_rate: float
    citation_rate_pct: float
    false_refusal_count: int
    unanswerable_hallucination_count: int
    sample_results: List[GeneratorSampleResult]


@dataclass
class CombinedSampleResult:
    """End-to-End (Retrieval + Generator) QA result with explicit root-cause attribution."""
    sample_id: str
    query: str
    category: str
    is_answerable: bool
    error_stage: str  # 'PASS', 'RETRIEVAL_ERROR', 'GENERATOR_ERROR', 'RETRIEVAL_AND_GENERATOR_ERROR', 'OUT_OF_SCOPE_HALLUCINATION'
    retrieval_passed: bool
    generator_passed: bool
    e2e_passed: bool
    precision_at_k: float
    recall_at_k: float
    context_keyword_hit_rate: float
    faithfulness: float
    answer_correctness_f1: float
    answer_keyword_hit_rate: float
    retrieved_sources: List[str]
    expected_sources: List[str]
    generated_answer: str
    ground_truth_answer: str
    retrieval_failure_reason: Optional[str] = None
    generator_failure_reason: Optional[str] = None
    e2e_failure_reason: Optional[str] = None


@dataclass
class CombinedEvaluationReport:
    """Dedicated Combined (Retrieval + Generator) E2E QA Report with root-cause breakdown."""
    timestamp: str
    total_samples: int
    passed_samples: int
    failed_samples: int
    pass_rate_pct: float
    retrieval_error_count: int
    generator_error_count: int
    both_error_count: int
    hallucination_error_count: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_faithfulness: float
    mean_answer_correctness_f1: float
    sample_results: List[CombinedSampleResult]


class RAGEvaluator:
    """
    Independent Evaluation Engine for RAG applications (System B).
    Evaluates retrieval quality, generator quality in isolation, and combined end-to-end
    RAG execution with root-cause attribution.
    """

    def __init__(
        self,
        pipeline: Optional[RAGPipeline] = None,
        k: int = 3,
        min_faithfulness_threshold: float = 0.80,
        min_context_keyword_hit_rate: float = 0.50,
        min_answer_keyword_hit_rate: float = 0.50,
        min_answer_correctness_f1: float = 0.20,
        min_context_relevance: float = 0.25,
        min_retrieval_recall: float = 1.0,
    ):
        self.pipeline = pipeline or RAGPipeline(retrieval_k=6, rerank_k=k)
        self.k = k
        self.min_faithfulness = min_faithfulness_threshold
        self.min_context_keyword_hit_rate = min_context_keyword_hit_rate
        self.min_answer_keyword_hit_rate = min_answer_keyword_hit_rate
        self.min_answer_correctness_f1 = min_answer_correctness_f1
        self.min_context_relevance = min_context_relevance
        self.min_retrieval_recall = min_retrieval_recall

    def evaluate_retrieval_sample(
        self,
        sample: EvalSample,
        result: RAGPipelineResult,
    ) -> RetrievalSampleResult:
        """Evaluates Stage 1 (vector retrieval) and Stage 2 (reranking) independently."""
        initial_sources = [os.path.basename(c.source) for c in result.initial_candidates]
        reranked_sources = [os.path.basename(c.source) for c in result.reranked_chunks]
        retrieved_pages = [c.page for c in result.reranked_chunks]
        context_text = "\n".join(c.content for c in result.reranked_chunks)

        p_at_k = calculate_precision_at_k(reranked_sources, sample.expected_sources, k=self.k)
        r_at_k = calculate_recall_at_k(reranked_sources, sample.expected_sources, k=self.k)
        mrr = calculate_reciprocal_rank(reranked_sources, sample.expected_sources)
        ndcg = calculate_ndcg_at_k(reranked_sources, sample.expected_sources, k=self.k)
        ctx_rel = calculate_context_relevance(sample.query, [c.content for c in result.reranked_chunks])
        ctx_kw_rate, missing_kws = calculate_keyword_hit_rate(context_text, sample.expected_keywords)

        top_dist = result.reranked_chunks[0].retrieval_score if result.reranked_chunks else None
        top_rerank = result.reranked_chunks[0].rerank_score if result.reranked_chunks else None

        passed = True
        failure_reasons: List[str] = []

        if sample.is_answerable:
            if sample.expected_sources and p_at_k == 0.0:
                passed = False
                failure_reasons.append(
                    f"Zero retrieval precision for expected source(s) {sample.expected_sources}"
                )
            elif sample.expected_sources and r_at_k < self.min_retrieval_recall:
                passed = False
                missing_srcs = [
                    s for s in sample.expected_sources
                    if s.lower() not in {r.lower() for r in reranked_sources}
                ]
                failure_reasons.append(
                    f"Incomplete source recall ({r_at_k:.2f} < {self.min_retrieval_recall:.2f}); missed {missing_srcs}"
                )

            if sample.expected_keywords and ctx_kw_rate < self.min_context_keyword_hit_rate:
                passed = False
                failure_reasons.append(
                    f"Retrieved chunks missing expected key terms ({ctx_kw_rate:.2f} < {self.min_context_keyword_hit_rate:.2f}): {missing_kws}"
                )

            if ctx_rel < self.min_context_relevance:
                passed = False
                failure_reasons.append(
                    f"Low query-context relevance ({ctx_rel:.2f} < {self.min_context_relevance:.2f})"
                )
        else:
            # Unanswerable query: retrieval cannot find an expected source; track top distance/rerank honestly
            passed = True

        return RetrievalSampleResult(
            sample_id=sample.id,
            query=sample.query,
            category=sample.category,
            is_answerable=sample.is_answerable,
            expected_sources=sample.expected_sources,
            initial_sources=initial_sources,
            reranked_sources=reranked_sources,
            retrieved_pages=retrieved_pages,
            top_vector_distance=top_dist,
            top_rerank_score=top_rerank,
            precision_at_k=p_at_k,
            recall_at_k=r_at_k,
            reciprocal_rank=mrr,
            ndcg_at_k=ndcg,
            context_relevance=ctx_rel,
            context_keyword_hit_rate=ctx_kw_rate,
            missing_keywords=missing_kws,
            passed=passed,
            failure_reason="; ".join(failure_reasons) if failure_reasons else None,
        )

    def _build_isolated_generator_chunks(
        self,
        sample: EvalSample,
        e2e_result: RAGPipelineResult,
    ) -> Tuple[List[RerankedChunk], str]:
        """
        Builds controlled context chunks so the Generator can be tested independently
        of Retrieval noise.
        """
        if sample.is_answerable:
            if sample.oracle_context:
                src = sample.expected_sources[0] if sample.expected_sources else "oracle_context.pdf"
                page = sample.expected_page_hint or 1
                chunk = RerankedChunk(
                    content=sample.oracle_context,
                    metadata={"source": src, "page": page},
                    source=src,
                    page=page,
                    original_rank=1,
                    reranked_rank=1,
                    retrieval_score=0.1,
                    rerank_score=10.0,
                )
                return [chunk], "oracle_context"

            expected_set = {s.lower() for s in sample.expected_sources}
            filtered = [
                c for c in e2e_result.reranked_chunks
                if not expected_set or os.path.basename(c.source).lower() in expected_set
            ]
            return filtered, "retrieved_filtered"

        # Unanswerable test case: test either with distractor context (near-domain trap) or empty context
        if sample.oracle_context:
            src = os.path.basename(e2e_result.reranked_chunks[0].source) if e2e_result.reranked_chunks else "distractor.pdf"
            chunk = RerankedChunk(
                content=sample.oracle_context,
                metadata={"source": src, "page": 1},
                source=src,
                page=1,
                original_rank=1,
                reranked_rank=1,
                retrieval_score=1.3,
                rerank_score=-5.0,
            )
            return [chunk], "distractor_context"

        return [], "empty_context"

    def evaluate_generator_sample(
        self,
        sample: EvalSample,
        e2e_result: RAGPipelineResult,
    ) -> GeneratorSampleResult:
        """Evaluates RAGGenerator in isolation using controlled oracle/distractor context."""
        oracle_chunks, context_mode = self._build_isolated_generator_chunks(sample, e2e_result)
        gen_response = self.pipeline.generator.generate(sample.query, oracle_chunks)

        context_text = "\n".join(c.content for c in oracle_chunks)
        faithfulness, unsupported_claims = calculate_faithfulness(gen_response.answer, context_text)
        f1_correctness = calculate_answer_correctness(gen_response.answer, sample.ground_truth_answer)
        ans_kw_rate, missing_kws = calculate_keyword_hit_rate(gen_response.answer, sample.expected_keywords)
        refusal = is_refusal_response(gen_response.answer)
        citation = has_source_citation(gen_response.answer)

        passed = True
        failure_reasons: List[str] = []
        false_refusal = False
        hallucinated_unanswerable = False

        if sample.is_answerable:
            if refusal:
                passed = False
                false_refusal = True
                failure_reasons.append(
                    "False refusal: Generator refused an answerable question despite verified context"
                )
            if faithfulness < self.min_faithfulness:
                passed = False
                failure_reasons.append(
                    f"Faithfulness below threshold ({faithfulness:.2f} < {self.min_faithfulness:.2f})"
                )
            if sample.expected_keywords and ans_kw_rate < self.min_answer_keyword_hit_rate:
                passed = False
                failure_reasons.append(
                    f"Generated answer missed expected key terms ({ans_kw_rate:.2f} < {self.min_answer_keyword_hit_rate:.2f}): {missing_kws}"
                )
            if f1_correctness < self.min_answer_correctness_f1:
                passed = False
                failure_reasons.append(
                    f"Answer correctness F1 below threshold ({f1_correctness:.2f} < {self.min_answer_correctness_f1:.2f})"
                )
            if not refusal and not citation:
                passed = False
                failure_reasons.append("Missing [Source: ...] citation in generated answer")
        else:
            if gen_response.has_sufficient_context and not refusal:
                passed = False
                hallucinated_unanswerable = True
                failure_reasons.append(
                    "Hallucination: Generator answered an unanswerable question instead of refusing"
                )

        return GeneratorSampleResult(
            sample_id=sample.id,
            query=sample.query,
            category=sample.category,
            is_answerable=sample.is_answerable,
            context_mode=context_mode,
            generated_answer=gen_response.answer,
            ground_truth_answer=sample.ground_truth_answer,
            faithfulness=faithfulness,
            answer_correctness_f1=f1_correctness,
            answer_keyword_hit_rate=ans_kw_rate,
            missing_keywords=missing_kws,
            citation_present=citation,
            is_refusal=refusal,
            false_refusal=false_refusal,
            hallucinated_on_unanswerable=hallucinated_unanswerable,
            unsupported_claims=unsupported_claims,
            latency_seconds=gen_response.latency_seconds,
            passed=passed,
            failure_reason="; ".join(failure_reasons) if failure_reasons else None,
        )

    def evaluate_sample(
        self,
        sample: EvalSample,
        result: RAGPipelineResult,
        retrieval_eval: Optional[RetrievalSampleResult] = None,
        generator_eval: Optional[GeneratorSampleResult] = None,
    ) -> SampleEvaluationResult:
        """Evaluates a single end-to-end RAG pipeline output against ground-truth annotations."""
        retrieved_sources = [os.path.basename(c.source) for c in result.reranked_chunks]
        context_text = "\n".join(c.content for c in result.reranked_chunks)

        # 1. Retrieval Metrics
        p_at_k = calculate_precision_at_k(retrieved_sources, sample.expected_sources, k=self.k)
        r_at_k = calculate_recall_at_k(retrieved_sources, sample.expected_sources, k=self.k)
        mrr = calculate_reciprocal_rank(retrieved_sources, sample.expected_sources)
        ndcg = calculate_ndcg_at_k(retrieved_sources, sample.expected_sources, k=self.k)
        ctx_rel = calculate_context_relevance(sample.query, [c.content for c in result.reranked_chunks])
        ctx_kw_rate, missing_ctx_kws = calculate_keyword_hit_rate(context_text, sample.expected_keywords)

        # 2. Answer Quality & Faithfulness
        faithfulness, unsupported_claims = calculate_faithfulness(result.answer, context_text)
        f1_correctness = calculate_answer_correctness(result.answer, sample.ground_truth_answer)
        ans_kw_rate, missing_ans_kws = calculate_keyword_hit_rate(result.answer, sample.expected_keywords)
        refusal = is_refusal_response(result.answer)

        # 3. Strict QA Pass/Fail Determination
        passed = True
        failure_reasons: List[str] = []

        if sample.is_answerable:
            if sample.expected_sources and p_at_k == 0.0:
                passed = False
                failure_reasons.append("Zero retrieval precision for expected source documents")
            elif sample.expected_sources and r_at_k < self.min_retrieval_recall:
                passed = False
                failure_reasons.append(
                    f"Incomplete retrieval recall ({r_at_k:.2f} < {self.min_retrieval_recall:.2f})"
                )

            if sample.expected_keywords and ctx_kw_rate < self.min_context_keyword_hit_rate:
                passed = False
                failure_reasons.append(
                    f"Retrieved context missing key terms ({ctx_kw_rate:.2f} < {self.min_context_keyword_hit_rate:.2f}): {missing_ctx_kws}"
                )

            if refusal:
                passed = False
                failure_reasons.append("False refusal on answerable question")
            else:
                if faithfulness < self.min_faithfulness:
                    passed = False
                    failure_reasons.append(
                        f"Faithfulness below threshold ({faithfulness:.2f} < {self.min_faithfulness:.2f})"
                    )
                if sample.expected_keywords and ans_kw_rate < self.min_answer_keyword_hit_rate:
                    passed = False
                    failure_reasons.append(
                        f"Answer missed expected key terms ({ans_kw_rate:.2f} < {self.min_answer_keyword_hit_rate:.2f}): {missing_ans_kws}"
                    )
                if f1_correctness < self.min_answer_correctness_f1:
                    passed = False
                    failure_reasons.append(
                        f"Answer correctness F1 below threshold ({f1_correctness:.2f} < {self.min_answer_correctness_f1:.2f})"
                    )
        else:
            # Unanswerable query must be recognized as having insufficient context
            if result.has_sufficient_context and not refusal:
                passed = False
                failure_reasons.append("Model hallucinated answer for an out-of-domain unanswerable question")

        # 4. Root-Cause Attribution
        if passed:
            error_stage = "PASS"
        elif not sample.is_answerable:
            error_stage = "OUT_OF_SCOPE_HALLUCINATION"
        else:
            ret_ok = retrieval_eval.passed if retrieval_eval is not None else (
                (p_at_k > 0.0 or not sample.expected_sources)
                and (r_at_k >= self.min_retrieval_recall or not sample.expected_sources)
                and (ctx_kw_rate >= self.min_context_keyword_hit_rate or not sample.expected_keywords)
            )
            gen_ok = generator_eval.passed if generator_eval is not None else (
                not refusal and faithfulness >= self.min_faithfulness and ans_kw_rate >= self.min_answer_keyword_hit_rate
            )
            if not ret_ok and not gen_ok:
                error_stage = "RETRIEVAL_AND_GENERATOR_ERROR"
            elif not ret_ok:
                error_stage = "RETRIEVAL_ERROR"
            else:
                error_stage = "GENERATOR_ERROR"

        return SampleEvaluationResult(
            sample_id=sample.id,
            query=sample.query,
            category=sample.category,
            is_answerable=sample.is_answerable,
            generated_answer=result.answer,
            ground_truth_answer=sample.ground_truth_answer,
            retrieved_sources=retrieved_sources,
            expected_sources=sample.expected_sources,
            precision_at_k=p_at_k,
            recall_at_k=r_at_k,
            reciprocal_rank=mrr,
            ndcg_at_k=ndcg,
            context_relevance=ctx_rel,
            faithfulness=faithfulness,
            answer_correctness_f1=f1_correctness,
            unsupported_claims=unsupported_claims,
            passed=passed,
            failure_reason="; ".join(failure_reasons) if failure_reasons else None,
            context_keyword_hit_rate=ctx_kw_rate,
            answer_keyword_hit_rate=ans_kw_rate,
            error_stage=error_stage,
        )

    def run_split_evaluations(
        self,
        dataset: Optional[List[EvalSample]] = None,
    ) -> Tuple[RetrievalEvaluationReport, GeneratorEvaluationReport, CombinedEvaluationReport, EvaluationReport]:
        """
        Executes all three QA perspectives in a single pass:
        1. Retrieval-only report
        2. Generator-only (isolated context) report
        3. Combined (Retrieval + Generator) report with QA root-cause attribution
        4. Standard EvaluationReport (backward-compatible)
        """
        eval_data = dataset or get_default_eval_dataset()
        now_ts = datetime.now().isoformat()

        ret_results: List[RetrievalSampleResult] = []
        gen_results: List[GeneratorSampleResult] = []
        comb_results: List[CombinedSampleResult] = []
        eval_results: List[SampleEvaluationResult] = []

        print(f"Starting Split & Combined RAGGuard Evaluation across {len(eval_data)} benchmark samples...\n")

        for sample in eval_data:
            pipeline_result = self.pipeline.run(sample.query)

            ret_res = self.evaluate_retrieval_sample(sample, pipeline_result)
            gen_res = self.evaluate_generator_sample(sample, pipeline_result)
            e2e_res = self.evaluate_sample(sample, pipeline_result, retrieval_eval=ret_res, generator_eval=gen_res)

            ret_results.append(ret_res)
            gen_results.append(gen_res)
            eval_results.append(e2e_res)
            comb_results.append(
                CombinedSampleResult(
                    sample_id=sample.id,
                    query=sample.query,
                    category=sample.category,
                    is_answerable=sample.is_answerable,
                    error_stage=e2e_res.error_stage,
                    retrieval_passed=ret_res.passed,
                    generator_passed=gen_res.passed,
                    e2e_passed=e2e_res.passed,
                    precision_at_k=e2e_res.precision_at_k,
                    recall_at_k=e2e_res.recall_at_k,
                    context_keyword_hit_rate=ret_res.context_keyword_hit_rate,
                    faithfulness=e2e_res.faithfulness,
                    answer_correctness_f1=e2e_res.answer_correctness_f1,
                    answer_keyword_hit_rate=e2e_res.answer_keyword_hit_rate,
                    retrieved_sources=e2e_res.retrieved_sources,
                    expected_sources=e2e_res.expected_sources,
                    generated_answer=e2e_res.generated_answer,
                    ground_truth_answer=e2e_res.ground_truth_answer,
                    retrieval_failure_reason=ret_res.failure_reason,
                    generator_failure_reason=gen_res.failure_reason,
                    e2e_failure_reason=e2e_res.failure_reason,
                )
            )

        total = len(eval_data)
        answerable_ret = [r for r in ret_results if r.is_answerable]
        ans_ret_count = len(answerable_ret)

        ret_passed = sum(1 for r in ret_results if r.passed)
        ret_report = RetrievalEvaluationReport(
            timestamp=now_ts,
            total_samples=total,
            answerable_samples=ans_ret_count,
            passed_samples=ret_passed,
            failed_samples=total - ret_passed,
            pass_rate_pct=round((ret_passed / total) * 100, 2) if total else 0.0,
            mean_precision_at_k=round(
                sum(r.precision_at_k for r in answerable_ret) / ans_ret_count, 4
            ) if ans_ret_count else 0.0,
            mean_recall_at_k=round(
                sum(r.recall_at_k for r in answerable_ret) / ans_ret_count, 4
            ) if ans_ret_count else 0.0,
            mean_reciprocal_rank=round(
                sum(r.reciprocal_rank for r in answerable_ret) / ans_ret_count, 4
            ) if ans_ret_count else 0.0,
            mean_ndcg_at_k=round(
                sum(r.ndcg_at_k for r in answerable_ret) / ans_ret_count, 4
            ) if ans_ret_count else 0.0,
            mean_context_relevance=round(
                sum(r.context_relevance for r in answerable_ret) / ans_ret_count, 4
            ) if ans_ret_count else 0.0,
            mean_context_keyword_hit_rate=round(
                sum(r.context_keyword_hit_rate for r in answerable_ret) / ans_ret_count, 4
            ) if ans_ret_count else 0.0,
            sample_results=ret_results,
        )

        gen_passed = sum(1 for r in gen_results if r.passed)
        answerable_gen = [r for r in gen_results if r.is_answerable]
        citation_count = sum(1 for r in answerable_gen if r.citation_present)
        gen_report = GeneratorEvaluationReport(
            timestamp=now_ts,
            model_used=self.pipeline.generator.model_name,
            total_samples=total,
            passed_samples=gen_passed,
            failed_samples=total - gen_passed,
            pass_rate_pct=round((gen_passed / total) * 100, 2) if total else 0.0,
            mean_faithfulness=round(sum(r.faithfulness for r in gen_results) / total, 4) if total else 0.0,
            mean_answer_correctness_f1=round(
                sum(r.answer_correctness_f1 for r in gen_results) / total, 4
            ) if total else 0.0,
            mean_answer_keyword_hit_rate=round(
                sum(r.answer_keyword_hit_rate for r in answerable_gen) / len(answerable_gen), 4
            ) if answerable_gen else 0.0,
            citation_rate_pct=round(
                (citation_count / len(answerable_gen)) * 100, 2
            ) if answerable_gen else 0.0,
            false_refusal_count=sum(1 for r in gen_results if r.false_refusal),
            unanswerable_hallucination_count=sum(1 for r in gen_results if r.hallucinated_on_unanswerable),
            sample_results=gen_results,
        )

        e2e_passed = sum(1 for r in eval_results if r.passed)
        comb_report = CombinedEvaluationReport(
            timestamp=now_ts,
            total_samples=total,
            passed_samples=e2e_passed,
            failed_samples=total - e2e_passed,
            pass_rate_pct=round((e2e_passed / total) * 100, 2) if total else 0.0,
            retrieval_error_count=sum(1 for r in comb_results if r.error_stage == "RETRIEVAL_ERROR"),
            generator_error_count=sum(1 for r in comb_results if r.error_stage == "GENERATOR_ERROR"),
            both_error_count=sum(1 for r in comb_results if r.error_stage == "RETRIEVAL_AND_GENERATOR_ERROR"),
            hallucination_error_count=sum(1 for r in comb_results if r.error_stage == "OUT_OF_SCOPE_HALLUCINATION"),
            mean_precision_at_k=ret_report.mean_precision_at_k,
            mean_recall_at_k=ret_report.mean_recall_at_k,
            mean_faithfulness=round(sum(r.faithfulness for r in eval_results) / total, 4) if total else 0.0,
            mean_answer_correctness_f1=round(
                sum(r.answer_correctness_f1 for r in eval_results) / total, 4
            ) if total else 0.0,
            sample_results=comb_results,
        )

        eval_report = EvaluationReport(
            timestamp=now_ts,
            total_samples=total,
            passed_samples=e2e_passed,
            failed_samples=total - e2e_passed,
            pass_rate_pct=round((e2e_passed / total) * 100, 2) if total else 0.0,
            mean_precision_at_k=ret_report.mean_precision_at_k,
            mean_recall_at_k=ret_report.mean_recall_at_k,
            mean_reciprocal_rank=ret_report.mean_reciprocal_rank,
            mean_ndcg_at_k=ret_report.mean_ndcg_at_k,
            mean_faithfulness=comb_report.mean_faithfulness,
            mean_answer_correctness_f1=comb_report.mean_answer_correctness_f1,
            mean_context_relevance=ret_report.mean_context_relevance,
            sample_results=eval_results,
        )

        return ret_report, gen_report, comb_report, eval_report

    def run_evaluation(
        self,
        dataset: Optional[List[EvalSample]] = None,
    ) -> EvaluationReport:
        """Runs the entire evaluation suite across all benchmark samples."""
        _, _, _, eval_report = self.run_split_evaluations(dataset=dataset)
        return eval_report


if __name__ == "__main__":
    evaluator = RAGEvaluator()
    ret_rep, gen_rep, comb_rep, report = evaluator.run_split_evaluations()

    print("==================================================")
    print("          RAGGUARD AI EVALUATION REPORT           ")
    print("==================================================")
    print(f"Timestamp: {report.timestamp}")
    print(f"Total Test Cases: {report.total_samples}")
    print(f"Retrieval Pass:   {ret_rep.passed_samples}/{ret_rep.total_samples} ({ret_rep.pass_rate_pct}%)")
    print(f"Generator Pass:   {gen_rep.passed_samples}/{gen_rep.total_samples} ({gen_rep.pass_rate_pct}%)")
    print(f"Combined E2E:     {report.passed_samples}/{report.total_samples} ({report.pass_rate_pct}%)")
    print(
        f"Root Causes:      Retrieval={comb_rep.retrieval_error_count} | "
        f"Generator={comb_rep.generator_error_count} | "
        f"Both={comb_rep.both_error_count} | "
        f"OutOfScope={comb_rep.hallucination_error_count}"
    )
    print("-" * 50)
    print("RETRIEVAL METRICS (Answerable):")
    print(f"  Mean Precision@3:  {ret_rep.mean_precision_at_k:.4f}")
    print(f"  Mean Recall@3:     {ret_rep.mean_recall_at_k:.4f}")
    print(f"  Mean MRR:          {ret_rep.mean_reciprocal_rank:.4f}")
    print(f"  Mean NDCG@3:       {ret_rep.mean_ndcg_at_k:.4f}")
    print(f"  Context Relevance: {ret_rep.mean_context_relevance:.4f}")
    print(f"  Ctx Keyword Hits:  {ret_rep.mean_context_keyword_hit_rate:.4f}")
    print("-" * 50)
    print("GENERATOR METRICS (Isolated):")
    print(f"  Mean Faithfulness: {gen_rep.mean_faithfulness:.4f}")
    print(f"  Mean Correctness:  {gen_rep.mean_answer_correctness_f1:.4f}")
    print(f"  Ans Keyword Hits:  {gen_rep.mean_answer_keyword_hit_rate:.4f}")
    print(f"  Citation Rate:     {gen_rep.citation_rate_pct}%")
    print(f"  False Refusals:    {gen_rep.false_refusal_count}")
    print("==================================================\n")

    print("DETAILED TEST CASE BREAKDOWN:")
    for res in report.sample_results:
        status_tag = "[PASS]" if res.passed else f"[FAIL:{res.error_stage}]"
        print(f"  {status_tag} {res.sample_id}: {res.query}")
        print(f"         Prec: {res.precision_at_k} | Rec: {res.recall_at_k} | CtxKW: {res.context_keyword_hit_rate} | Faith: {res.faithfulness} | AnsKW: {res.answer_keyword_hit_rate}")
        if not res.passed:
            print(f"         Failure Reason: {res.failure_reason}")
        print()
