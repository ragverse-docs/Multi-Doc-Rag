"""
Comparative evaluation of retrieval strategies in Multi-Doc-RAG.

Experiments:
E1: Dense retrieval only
E2: BM25 retrieval only
E3: Hybrid retrieval (Dense + BM25 + RRF)
E4: Hybrid retrieval + Cross-Encoder reranking

Metrics:
Hit@1, Hit@3, Hit@5, MRR, Average Latency, P50, P95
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

from app.pinecone_service import query_dense
from app.sparse_store import query_sparse
from app.retrieval_service import hybrid_retrieve
from app.reranker_service import rerank_chunks

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(EVAL_DIR, "eval_dataset.json")

RESULTS_PATH = os.path.join(
    EVAL_DIR,
    "comparison_results_filtered.json"
)

TOP_K = 5
RETRIEVAL_TOP_K = 20

# Only these documents will be used for research evaluation
EVAL_DOCS = [
    "JD_ICICI PO Program.pdf",
    "Trainee_Production_Engineer_Mechanical_Fresher_JD.docx",
]


def load_dataset():
    """Load evaluation dataset."""

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset is empty or invalid.")

    return dataset


def is_relevant(chunk, expected_doc, expected_keywords):
    """Check document name and expected keyword relevance."""

    doc_name = chunk.get("doc_name", "")
    text = chunk.get("text", "").lower()

    document_match = (
        expected_doc.lower() == doc_name.lower()
    )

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

    index = round(
        (percent / 100) * (len(ordered) - 1)
    )

    return ordered[index]


def warmup():
    """Initialize all retrieval and reranking components."""

    logger.info("Starting comparative benchmark warm-up...")

    question = "What are the responsibilities and qualifications?"

    # Dense retrieval warm-up
    query_dense(
        question,
        top_k=RETRIEVAL_TOP_K,
        doc_filter=EVAL_DOCS
    )

    # Sparse retrieval warm-up
    query_sparse(
        question,
        top_k=RETRIEVAL_TOP_K,
        doc_filter=EVAL_DOCS
    )

    # Hybrid retrieval warm-up
    hybrid_chunks = hybrid_retrieve(
    question,
    doc_filter=EVAL_DOCS
   )

    # Cross-Encoder warm-up
    rerank_chunks(
        question,
        hybrid_chunks,
        top_k=TOP_K
    )

    logger.info("Warm-up completed.")


def retrieve_results(method, question):
    """Execute retrieval using only evaluation documents."""

    if method == "dense":
        return query_dense(
            question,
            top_k=RETRIEVAL_TOP_K,
            doc_filter=EVAL_DOCS
        )

    elif method == "bm25":
        return query_sparse(
            question,
            top_k=RETRIEVAL_TOP_K,
            doc_filter=EVAL_DOCS
        )

    elif method == "hybrid":
        return hybrid_retrieve(
            question,
            doc_filter=EVAL_DOCS
        )

    elif method == "hybrid_reranker":
        chunks = hybrid_retrieve(
            question,
            doc_filter=EVAL_DOCS
        )

        return rerank_chunks(
            question,
            chunks,
            top_k=TOP_K
        )

    else:
        raise ValueError(f"Unknown retrieval method: {method}")


def evaluate_method(method, dataset):
    """Evaluate one retrieval strategy on the full dataset."""

    logger.info("Starting experiment: %s", method)

    results = []
    latencies = []

    for index, item in enumerate(dataset, start=1):

        question = item["question"]

        expected_doc = item["doc_name"]

        expected_keywords = item["expected_keywords"]

        start_time = time.perf_counter()

        retrieved_chunks = retrieve_results(
            method,
            question
        )

        # Measure retrieval and reranking time
        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Evaluate only the top five results
        top_chunks = retrieved_chunks[:TOP_K]

        relevant_ranks = [
            rank
            for rank, chunk in enumerate(
                top_chunks,
                start=1
            )
            if is_relevant(
                chunk,
                expected_doc,
                expected_keywords
            )
        ]

        hit_at_1 = int(
            any(rank <= 1 for rank in relevant_ranks)
        )

        hit_at_3 = int(
            any(rank <= 3 for rank in relevant_ranks)
        )

        hit_at_5 = int(
            any(rank <= 5 for rank in relevant_ranks)
        )

        reciprocal_rank = (
            1 / relevant_ranks[0]
            if relevant_ranks
            else 0.0
        )

        result = {
            "id": item["id"],
            "question": question,
            "expected_document": expected_doc,
            "relevant_ranks": relevant_ranks,
            "hit_at_1": hit_at_1,
            "hit_at_3": hit_at_3,
            "hit_at_5": hit_at_5,
            "reciprocal_rank": reciprocal_rank,
            "latency_ms": round(latency_ms, 2),
            "top_result": (
                top_chunks[0].get("doc_name")
                if top_chunks
                else None
            ),
        }

        results.append(result)
        latencies.append(latency_ms)

        logger.info(
            "%s | Q%d/%d | Hit@1=%d | Hit@5=%d | %.2f ms",
            method,
            index,
            len(dataset),
            hit_at_1,
            hit_at_5,
            latency_ms,
        )

    total = len(results)

    metrics = {
        "total_questions": total,

        "hit_at_1": round(
            sum(r["hit_at_1"] for r in results) / total,
            4
        ),

        "hit_at_3": round(
            sum(r["hit_at_3"] for r in results) / total,
            4
        ),

        "hit_at_5": round(
            sum(r["hit_at_5"] for r in results) / total,
            4
        ),

        "mrr": round(
            mean(r["reciprocal_rank"] for r in results),
            4
        ),

        "average_latency_ms": round(
            mean(latencies),
            2
        ),

        "p50_latency_ms": round(
            percentile(latencies, 50),
            2
        ),

        "p95_latency_ms": round(
            percentile(latencies, 95),
            2
        ),
    }

    return {
        "metrics": metrics,
        "query_results": results,
    }


def main():
    """Run all four comparative experiments."""

    dataset = load_dataset()

    logger.info(
        "Total evaluation questions: %d",
        len(dataset)
    )

    warmup()

    experiments = {
        "E1_Dense": "dense",
        "E2_BM25": "bm25",
        "E3_Hybrid_RRF": "hybrid",
        "E4_Hybrid_RRF_CrossEncoder": "hybrid_reranker",
    }

    comparison = {}

    for experiment_name, method in experiments.items():

        experiment_results = evaluate_method(
            method,
            dataset
        )

        comparison[experiment_name] = experiment_results

    output = {
        "evaluation_type": "Comparative Retrieval Evaluation",
        "dataset": "ICICI Bank and Zen Technologies",
        "evaluation_documents": EVAL_DOCS,
        "total_questions": len(dataset),
        "top_k": TOP_K,
        "warmup_performed": True,
        "experiments": comparison,
    }

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== COMPARATIVE RESULTS ==========")

    print(
        f"{'Experiment':<30} "
        f"{'Hit@1':<10} "
        f"{'Hit@3':<10} "
        f"{'Hit@5':<10} "
        f"{'MRR':<10} "
        f"{'Avg(ms)':<12}"
    )

    print("-" * 85)

    for name, data in comparison.items():

        metrics = data["metrics"]

        print(
            f"{name:<30} "
            f"{metrics['hit_at_1']:<10} "
            f"{metrics['hit_at_3']:<10} "
            f"{metrics['hit_at_5']:<10} "
            f"{metrics['mrr']:<10} "
            f"{metrics['average_latency_ms']:<12}"
        )

    print("\nResults saved to:")
    print(RESULTS_PATH)


if __name__ == "__main__":
    main()