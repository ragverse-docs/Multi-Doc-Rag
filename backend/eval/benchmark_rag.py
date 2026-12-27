
"""
Benchmark hybrid RAG retrieval with Cross-Encoder reranking.

Metrics:
- Hit@1, Hit@3, Hit@5
- Mean Reciprocal Rank (MRR)
- Average latency
- P50 and P95 latency

Note:
This evaluates retrieval relevance, not generated answer quality.
Warm-up is performed before latency measurements.
"""

import json
import os
import sys
import time
import logging
from statistics import mean

# Add backend directory to Python path
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND_DIR)

from app.retrieval_service import hybrid_retrieve
from app.reranker_service import rerank_chunks

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(EVAL_DIR, "eval_dataset.json")
RESULTS_PATH = os.path.join(EVAL_DIR, "benchmark_results.json")


def load_dataset():
    """Load evaluation questions."""

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset is empty or invalid.")

    return dataset


def is_relevant(chunk, expected_doc, expected_keywords):
    """
    Check whether a retrieved chunk belongs to the expected document
    and contains at least one expected keyword.
    """

    doc_name = chunk.get("doc_name", "")
    text = chunk.get("text", "").lower()

    document_match = expected_doc.lower() == doc_name.lower()

    keyword_match = any(
        keyword.lower() in text
        for keyword in expected_keywords
    )

    return document_match and keyword_match


def percentile(values, percent):
    """Calculate percentile using sorted observations."""

    if not values:
        return 0.0

    ordered = sorted(values)
    index = round((percent / 100) * (len(ordered) - 1))

    return ordered[index]


def warmup():
    """
    Initialize retrieval and reranking models before benchmarking.

    Warm-up execution is excluded from measured query latency.
    """

    logger.info("Starting benchmark warm-up...")

    warmup_question = "What are the responsibilities and qualifications?"

    # Initialize dense and sparse retrieval components
    warmup_chunks = hybrid_retrieve(warmup_question)

    # Initialize Cross-Encoder reranking model
    rerank_chunks(
        warmup_question,
        warmup_chunks,
        top_k=5,
    )

    logger.info("Warm-up completed successfully.")


def evaluate_query(item):
    """Retrieve, rerank, and evaluate one question."""

    question = item["question"]
    expected_doc = item["doc_name"]
    expected_keywords = item["expected_keywords"]

    start_time = time.perf_counter()

    # Stage 1: Hybrid retrieval (Dense + BM25 + RRF)
    retrieved_chunks = hybrid_retrieve(question)

    # Stage 2: Cross-Encoder reranking
    reranked_chunks = rerank_chunks(
        question,
        retrieved_chunks,
        top_k=5,
    )

    latency_ms = (time.perf_counter() - start_time) * 1000

    # Identify relevant chunks and their ranks
    relevant_ranks = [
        rank
        for rank, chunk in enumerate(reranked_chunks, start=1)
        if is_relevant(chunk, expected_doc, expected_keywords)
    ]

    # Calculate retrieval metrics
    hit_at_1 = int(any(rank <= 1 for rank in relevant_ranks))
    hit_at_3 = int(any(rank <= 3 for rank in relevant_ranks))
    hit_at_5 = int(any(rank <= 5 for rank in relevant_ranks))

    reciprocal_rank = (
        1 / relevant_ranks[0]
        if relevant_ranks
        else 0.0
    )

    return {
        "id": item["id"],
        "question": question,
        "expected_document": expected_doc,
        "retrieved_count": len(retrieved_chunks),
        "reranked_count": len(reranked_chunks),
        "relevant_ranks": relevant_ranks,
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_3,
        "hit_at_5": hit_at_5,
        "reciprocal_rank": reciprocal_rank,
        "latency_ms": round(latency_ms, 2),
        "top_result": (
            reranked_chunks[0].get("doc_name")
            if reranked_chunks
            else None
        ),
        "top_rerank_score": (
            round(
                float(reranked_chunks[0].get("rerank_score", 0.0)),
                4,
            )
            if reranked_chunks
            else None
        ),
    }


def main():
    """Run the complete benchmark."""

    dataset = load_dataset()

    logger.info("Starting RAG retrieval benchmark")
    logger.info("Total evaluation questions: %d", len(dataset))

    # Initialize models before measuring query latency
    warmup()

    results = []
    latencies = []

    for index, item in enumerate(dataset, start=1):

        logger.info(
            "Evaluating question %d/%d",
            index,
            len(dataset),
        )

        try:
            result = evaluate_query(item)

            results.append(result)
            latencies.append(result["latency_ms"])

            logger.info(
                "Q%d | Hit@1=%d | Hit@5=%d | Latency=%.2f ms",
                index,
                result["hit_at_1"],
                result["hit_at_5"],
                result["latency_ms"],
            )

        except Exception:
            logger.exception(
                "Failed to evaluate question ID %s",
                item.get("id"),
            )
            raise

    total = len(results)

    # Calculate aggregate metrics
    metrics = {
        "total_questions": total,

        "hit_at_1": round(
            sum(r["hit_at_1"] for r in results) / total,
            4,
        ),

        "hit_at_3": round(
            sum(r["hit_at_3"] for r in results) / total,
            4,
        ),

        "hit_at_5": round(
            sum(r["hit_at_5"] for r in results) / total,
            4,
        ),

        "mrr": round(
            mean(r["reciprocal_rank"] for r in results),
            4,
        ),

        "average_latency_ms": round(
            mean(latencies),
            2,
        ),

        "p50_latency_ms": round(
            percentile(latencies, 50),
            2,
        ),

        "p95_latency_ms": round(
            percentile(latencies, 95),
            2,
        ),
    }

    output = {
        "evaluation_type": "Hybrid Retrieval + Cross-Encoder Reranking",
        "dataset": "ICICI Bank and Zen Technologies",
        "warmup_performed": True,
        "metrics": metrics,
        "query_results": results,
    }

    # Save benchmark results
    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Display results
    print("\n========== BENCHMARK RESULTS ==========")

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    print("\nWarm-up performed: Yes")
    print("Results saved to:", RESULTS_PATH)


if __name__ == "__main__":
    main()