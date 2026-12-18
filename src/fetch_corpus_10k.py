"""Resumable 20-query arXiv corpus collector and deduplicator."""

import argparse
import json
import re
import time
from typing import Any

import arxiv

from config_10k import (
    ARXIV_DELAY_SECONDS,
    ARXIV_NUM_RETRIES,
    ARXIV_PAGE_SIZE,
    CORPUS_10K_PATH,
    CORPUS_REPORT_PATH,
    FETCH_META_10K_PATH,
    LOW_VOLUME_THRESHOLD,
    MAX_PAPERS_PER_QUERY,
    QUERIES_10K,
    RAW_BY_QUERY_DIR,
    ensure_dirs_10k,
)


def clean_text(text: str) -> str:
    """Normalize newlines and repeated whitespace into single spaces."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def canonical_arxiv_id(result: arxiv.Result) -> str:
    """Extract canonical arXiv ID strictly as a version-stripped string."""
    short_id = str(result.get_short_id())
    return re.sub(r"v\d+$", "", short_id)


def load_jsonl(path) -> list[dict[str, Any]]:
    """Read JSONL records from path."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl_atomic(path, records: list[dict[str, Any]]) -> None:
    """Write JSONL atomically via a temporary file."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def fetch_single_query(
    client: arxiv.Client, query_cfg: dict[str, str], force: bool
) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Fetch or load cached arXiv results for one query."""
    qid = query_cfg["qid"]
    cache_path = RAW_BY_QUERY_DIR / f"{qid}.jsonl"
    warnings: list[str] = []

    if cache_path.exists() and cache_path.stat().st_size > 0 and not force:
        cached = load_jsonl(cache_path)
        print(f"[fetch_corpus_10k] {qid} ({query_cfg['short_name']}): loaded {len(cached)} cached docs from {cache_path.name}.")
        return cached, warnings, True

    print(f"[fetch_corpus_10k] Fetching {qid} ({query_cfg['short_name']}): {query_cfg['arxiv_fetch_query']}")
    search = arxiv.Search(
        query=query_cfg["arxiv_fetch_query"],
        max_results=MAX_PAPERS_PER_QUERY,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    records: list[dict[str, Any]] = []
    seen_in_query: set[str] = set()

    try:
        for result in client.results(search):
            doc_id = canonical_arxiv_id(result)
            if doc_id in seen_in_query:
                continue
            seen_in_query.add(doc_id)
            records.append(
                {
                    "doc_id": str(doc_id),
                    "title": clean_text(result.title),
                    "abstract": clean_text(result.summary),
                    "published": result.published.isoformat() if result.published else "",
                    "primary_category": str(result.primary_category or ""),
                    "query_qid": qid,
                }
            )
    except arxiv.UnexpectedEmptyPageError as exc:
        msg = f"{qid}: arXiv returned empty page after {len(records)} results ({exc})"
        warnings.append(msg)
        print(f"[fetch_corpus_10k] WARNING: {msg}")
    except Exception as exc:
        msg = f"{qid}: fetch interrupted after {len(records)} results ({type(exc).__name__}: {exc})"
        warnings.append(msg)
        print(f"[fetch_corpus_10k] WARNING: {msg}")

    if records:
        write_jsonl_atomic(cache_path, records)
        print(f"[fetch_corpus_10k] {qid} ({query_cfg['short_name']}): cached {len(records)} docs to {cache_path.name}.")
    else:
        raise RuntimeError(f"Zero records fetched for {qid}; aborting so incomplete cache is not saved.")

    return records, warnings, False


def write_corpus_report(
    per_query_stats: list[dict[str, Any]],
    total_raw: int,
    total_unique: int,
    total_dups: int,
    elapsed_sec: float,
    warnings: list[str],
    top2_by_q: dict[str, list[str]],
) -> None:
    """Write the 20-query corpus collection & topical sanity report."""
    lines: list[str] = []
    lines.append("# Corpus Collection & Topical Coverage Report\n")

    lines.append("## 1. Overall Summary")
    lines.append(f"- **Total raw records fetched across Q1–Q20:** {total_raw}")
    lines.append(f"- **Total unique documents in `data_10k/corpus_10k.jsonl`:** {total_unique}")
    lines.append(f"- **Total cross-query duplicates removed:** {total_dups}")
    lines.append(f"- **Total runtime:** {elapsed_sec:.2f}s")
    if warnings:
        lines.append("- **Warnings/Retries:**")
        for w in warnings:
            lines.append(f"  - {w}")
    else:
        lines.append("- **Warnings/Retries:** None.")
    lines.append("")

    lines.append("## 2. Per-Query Volume Table (Q1–Q20)")
    lines.append("| `qid` | `short_name` | `fetched_count` | `unique_contribution_count` | `status` |")
    lines.append("| --- | --- | ---: | ---: | --- |")
    for st in per_query_stats:
        lines.append(
            f"| {st['qid']} | {st['short_name']} | {st['fetched_count']} | "
            f"{st['unique_contribution_count']} | {st['status']} |"
        )
    lines.append("")

    lines.append("## 3. Topical Sanity Spot-Check (Q11–Q20)")
    for q in QUERIES_10K[10:]:
        qid = q["qid"]
        titles = top2_by_q.get(qid, [])
        lines.append(f"### {qid} ({q['short_name']})")
        for rank_idx, title in enumerate(titles[:2], start=1):
            lines.append(f"{rank_idx}. {title}")
    lines.append("")

    CORPUS_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[fetch_corpus_10k] Wrote report to {CORPUS_REPORT_PATH}.")


def fetch_all(force: bool = False) -> None:
    """Fetch all 20 queries with caching, deduplicate globally, and write corpus_10k.jsonl."""
    ensure_dirs_10k()
    t_start = time.perf_counter()

    client = arxiv.Client(
        page_size=ARXIV_PAGE_SIZE,
        delay_seconds=ARXIV_DELAY_SECONDS,
        num_retries=ARXIV_NUM_RETRIES,
    )

    per_query_records: dict[str, list[dict[str, Any]]] = {}
    all_warnings: list[str] = []

    for q in QUERIES_10K:
        recs, q_warnings, _from_cache = fetch_single_query(client, q, force=force)
        per_query_records[q["qid"]] = recs
        all_warnings.extend(q_warnings)

    # Global deduplication preserving source_qids list
    global_docs: dict[str, dict[str, Any]] = {}
    per_query_stats: list[dict[str, Any]] = []
    top2_by_q: dict[str, list[str]] = {}
    total_raw = 0

    for q in QUERIES_10K:
        qid = q["qid"]
        recs = per_query_records[qid]
        total_raw += len(recs)
        top2_by_q[qid] = [r["title"] for r in recs[:2]]

        unique_contrib = 0
        for rec in recs:
            did = str(rec["doc_id"])
            if did not in global_docs:
                unique_contrib += 1
                global_docs[did] = {
                    "doc_id": did,
                    "title": rec["title"],
                    "abstract": rec["abstract"],
                    "published": rec["published"],
                    "primary_category": rec["primary_category"],
                    "source_qids": [qid],
                }
            else:
                if qid not in global_docs[did]["source_qids"]:
                    global_docs[did]["source_qids"].append(qid)

        status = "OK" if len(recs) >= LOW_VOLUME_THRESHOLD else "LOW"
        per_query_stats.append(
            {
                "qid": qid,
                "short_name": q["short_name"],
                "fetched_count": len(recs),
                "unique_contribution_count": unique_contrib,
                "status": status,
            }
        )

    corpus_list = list(global_docs.values())
    write_jsonl_atomic(CORPUS_10K_PATH, corpus_list)

    elapsed = time.perf_counter() - t_start
    total_unique = len(corpus_list)
    total_dups = total_raw - total_unique

    meta_payload = {
        "total_raw_fetched": total_raw,
        "total_unique_docs": total_unique,
        "total_cross_query_duplicates": total_dups,
        "runtime_seconds": round(elapsed, 2),
        "warnings": all_warnings,
        "per_query": per_query_stats,
    }
    FETCH_META_10K_PATH.write_text(
        json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    write_corpus_report(
        per_query_stats=per_query_stats,
        total_raw=total_raw,
        total_unique=total_unique,
        total_dups=total_dups,
        elapsed_sec=elapsed,
        warnings=all_warnings,
        top2_by_q=top2_by_q,
    )
    print(
        f"[fetch_corpus_10k] Complete: raw={total_raw}, unique={total_unique}, "
        f"duplicates={total_dups}, elapsed={elapsed:.2f}s."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch 20-query arXiv corpus cleanly.")
    parser.add_argument("--force", action="store_true", help="Re-fetch cached per-query JSONLs.")
    args = parser.parse_args()
    fetch_all(force=args.force)


if __name__ == "__main__":
    main()
