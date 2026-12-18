"""First-stage BM25 and multiplicative-gated BM25+QE retrieval over the 10K corpus."""

import json
import time
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from config_10k import (
    CONTRASTIVE_LEXICON,
    CORPUS_10K_PATH,
    QE_WEIGHT,
    QUERIES_10K,
    RUNS_10K_DIR,
    STAGE1_TOP_K,
    ensure_dirs_10k,
    tokenize,
)


def load_corpus_10k() -> list[dict[str, Any]]:
    """Load corpus documents from data_10k/corpus_10k.jsonl."""
    if not CORPUS_10K_PATH.exists():
        raise FileNotFoundError(f"Corpus not found at {CORPUS_10K_PATH}.")
    docs: list[dict[str, Any]] = []
    with CORPUS_10K_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                rec["doc_id"] = str(rec["doc_id"])
                docs.append(rec)
    return docs


def max_normalize(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D array by its maximum value with zero-division guard."""
    if len(values) == 0:
        return values
    vmax = float(np.max(values))
    if vmax <= 0.0:
        return np.zeros_like(values, dtype=float)
    return values / vmax


def save_json(path, payload: Any) -> None:
    """Write JSON payload atomically."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def main() -> None:
    ensure_dirs_10k()

    t0 = time.perf_counter()
    docs = load_corpus_10k()
    tokenized_corpus = [tokenize(f"{d['title']} {d['abstract']}") for d in docs]
    bm25 = BM25Okapi(tokenized_corpus)
    index_runtime = time.perf_counter() - t0
    print(f"[run_stage1_10k] Indexed {len(docs)} documents in {index_runtime:.2f}s.")

    t1 = time.perf_counter()
    lex_tokens = [tok for term in CONTRASTIVE_LEXICON for tok in tokenize(term)]
    raw_lex_scores = np.asarray(bm25.get_scores(lex_tokens), dtype=float)
    lex_norm = max_normalize(raw_lex_scores)

    bm25_base_run: dict[str, list[dict[str, Any]]] = {}
    bm25_qe_run: dict[str, list[dict[str, Any]]] = {}
    overlap_stats: list[dict[str, Any]] = []

    for q in QUERIES_10K:
        qid = q["qid"]
        q_tokens = tokenize(q["search_query"])
        raw_base_scores = np.asarray(bm25.get_scores(q_tokens), dtype=float)
        base_norm = max_normalize(raw_base_scores)

        base_top = np.argsort(-raw_base_scores, kind="mergesort")[:STAGE1_TOP_K]
        bm25_base_run[qid] = [
            {
                "doc_id": str(docs[idx]["doc_id"]),
                "rank": rank,
                "score": round(float(raw_base_scores[idx]), 6),
            }
            for rank, idx in enumerate(base_top, start=1)
        ]

        qe_scores = base_norm * (1.0 + QE_WEIGHT * lex_norm)
        qe_top = np.argsort(-qe_scores, kind="mergesort")[:STAGE1_TOP_K]
        bm25_qe_run[qid] = [
            {
                "doc_id": str(docs[idx]["doc_id"]),
                "rank": rank,
                "qe_score": round(float(qe_scores[idx]), 6),
                "base_score": round(float(raw_base_scores[idx]), 6),
                "lex_score": round(float(raw_lex_scores[idx]), 6),
            }
            for rank, idx in enumerate(qe_top, start=1)
        ]

        base_ids_10 = {r["doc_id"] for r in bm25_base_run[qid][:10]}
        qe_ids_10 = {r["doc_id"] for r in bm25_qe_run[qid][:10]}
        base_ids_50 = {r["doc_id"] for r in bm25_base_run[qid][:50]}
        qe_ids_50 = {r["doc_id"] for r in bm25_qe_run[qid][:50]}

        overlap_stats.append(
            {
                "qid": qid,
                "short_name": q["short_name"],
                "top10_overlap": len(base_ids_10 & qe_ids_10),
                "top50_overlap": len(base_ids_50 & qe_ids_50),
            }
        )

    query_runtime = time.perf_counter() - t1
    save_json(RUNS_10K_DIR / "bm25_base.json", bm25_base_run)
    save_json(RUNS_10K_DIR / "bm25_qe.json", bm25_qe_run)
    save_json(
        RUNS_10K_DIR / "stage1_stats.json",
        {
            "corpus_size": len(docs),
            "index_runtime_seconds": round(index_runtime, 3),
            "query_runtime_seconds": round(query_runtime, 3),
            "overlap_by_query": overlap_stats,
        },
    )
    print(f"[run_stage1_10k] Completed Top-{STAGE1_TOP_K} retrieval for {len(QUERIES_10K)} queries in {query_runtime:.2f}s.")


if __name__ == "__main__":
    main()
