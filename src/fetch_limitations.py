"""Fetch and parse Limitations/Discussion HTML sections for the 10K candidate pool."""

import argparse
import json
import re
import time
from typing import Any

from bs4 import BeautifulSoup
import requests

from config_10k import (
    CORPUS_10K_PATH,
    LIMITATIONS_CACHE_PATH,
    QUERIES_10K,
    RUNS_10K_DIR,
    STAGE2_REPORT_PATH,
    ensure_dirs_10k,
)

USER_AGENT = "CS6200-CounterEvidence-IR-Research/1.0 (academic research parser; polite rate-limit)"
ARXIV_HTML_TIMEOUT = 10
AR5IV_HTML_TIMEOUT = 8
POLITE_DELAY_SECONDS = 0.6

MIN_WORDS = 25
MAX_WORDS = 350

LIMITATIONS_RE = re.compile(
    r"\b(limitation|limitations|weakness|weaknesses|shortcoming|shortcomings|drawback|drawbacks|threats to validity)\b",
    re.IGNORECASE,
)
DISCUSSION_RE = re.compile(
    r"\b(discussion|conclusion|conclusions|broader impact|future work)\b",
    re.IGNORECASE,
)


def normalize_ws(text: str) -> str:
    """Normalize whitespace to single spaces."""
    return re.sub(r"\s+", " ", text or "").strip()


def heading_level(tag_name: str) -> int:
    """Return integer heading level 1..6."""
    if tag_name and len(tag_name) == 2 and tag_name[0].lower() == "h" and tag_name[1].isdigit():
        return int(tag_name[1])
    return 6


def extract_paragraphs_for_heading(heading_tag) -> str:
    """Extract clean paragraph text belonging to a matching heading."""
    section_parent = heading_tag.find_parent("section")
    paragraphs: list[str] = []

    if section_parent is not None:
        first_h = section_parent.find(["h1", "h2", "h3", "h4", "h5", "h6"])
        if first_h == heading_tag:
            for p in section_parent.find_all("p"):
                txt = normalize_ws(p.get_text(" ", strip=True))
                if txt:
                    paragraphs.append(txt)
            return " ".join(paragraphs)

    # Fallback: walk siblings until next heading of same or higher level
    lvl = heading_level(heading_tag.name)
    for sib in heading_tag.find_next_siblings():
        if sib.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            if heading_level(sib.name) <= lvl:
                break
        if sib.name == "p":
            txt = normalize_ws(sib.get_text(" ", strip=True))
            if txt:
                paragraphs.append(txt)
        elif sib.name in {"div", "section"}:
            # Stop if sibling contains a same/higher heading directly
            sub_h = sib.find(["h1", "h2", "h3", "h4", "h5", "h6"])
            if sub_h and heading_level(sub_h.name) <= lvl:
                break
            for p in sib.find_all("p"):
                txt = normalize_ws(p.get_text(" ", strip=True))
                if txt:
                    paragraphs.append(txt)

    return " ".join(paragraphs)


def parse_html_section(html_text: str) -> tuple[str, str, int, str]:
    """Parse HTML for Priority 1 (limitations) then Priority 2 (discussion).

    Returns (section_type, section_heading, word_count, section_text).
    """
    soup = BeautifulSoup(html_text, "html.parser")
    headings = soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])

    for sec_type, pattern in (("limitations", LIMITATIONS_RE), ("discussion", DISCUSSION_RE)):
        for h in headings:
            h_text = normalize_ws(h.get_text(" ", strip=True))
            if not h_text or not pattern.search(h_text):
                continue
            raw_body = extract_paragraphs_for_heading(h)
            words = raw_body.split()
            if len(words) < MIN_WORDS:
                continue
            capped_words = words[:MAX_WORDS]
            return sec_type, h_text, len(capped_words), " ".join(capped_words)

    return "none", "", 0, ""


def fetch_html_for_doc(session: requests.Session, doc_id: str, last_req_time: list[float]) -> dict[str, Any]:
    """Fetch arxiv.org/html with ar5iv fallback and polite delay."""
    def polite_get(url: str, timeout: int) -> tuple[int, str]:
        for attempt in range(2):
            elapsed = time.perf_counter() - last_req_time[0]
            if elapsed < POLITE_DELAY_SECONDS:
                time.sleep(POLITE_DELAY_SECONDS - elapsed)
            last_req_time[0] = time.perf_counter()
            try:
                resp = session.get(url, timeout=timeout)
                status = int(resp.status_code)
                if status in (429, 503) and attempt == 0:
                    time.sleep(5.0)
                    continue
                return status, resp.text if status == 200 else ""
            except requests.RequestException:
                return 0, ""
        return 0, ""

    status1, html1 = polite_get(f"https://arxiv.org/html/{doc_id}", ARXIV_HTML_TIMEOUT)
    if status1 == 200 and html1:
        sec_type, sec_head, wc, sec_text = parse_html_section(html1)
        return {
            "doc_id": doc_id,
            "source": "arxiv_html",
            "http_status": status1,
            "section_type": sec_type,
            "section_heading": sec_head,
            "word_count": wc,
            "section_text": sec_text,
        }

    status2, html2 = polite_get(f"https://ar5iv.labs.arxiv.org/html/{doc_id}", AR5IV_HTML_TIMEOUT)
    if status2 == 200 and html2:
        sec_type, sec_head, wc, sec_text = parse_html_section(html2)
        return {
            "doc_id": doc_id,
            "source": "ar5iv_html",
            "http_status": status2,
            "section_type": sec_type,
            "section_heading": sec_head,
            "word_count": wc,
            "section_text": sec_text,
        }

    return {
        "doc_id": doc_id,
        "source": "none",
        "http_status": status2 if status2 != 0 else status1,
        "section_type": "none",
        "section_heading": "",
        "word_count": 0,
        "section_text": "",
    }


def load_cache() -> dict[str, dict[str, Any]]:
    """Load existing limitations_cache.jsonl records keyed by doc_id (ignore http_status==0 errors)."""
    cached: dict[str, dict[str, Any]] = {}
    if not LIMITATIONS_CACHE_PATH.exists():
        return cached
    with LIMITATIONS_CACHE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                if int(rec.get("http_status", 0)) == 0:
                    continue
                rec["doc_id"] = str(rec["doc_id"])
                cached[rec["doc_id"]] = rec
    return cached


def generate_segment2_report(
    candidate_ids: list[str],
    cache: dict[str, dict[str, Any]],
    fetch_runtime: float,
) -> None:
    """Write reports_10k/segment2_stage1_limitations.md."""
    stage1_stats = json.loads((RUNS_10K_DIR / "stage1_stats.json").read_text(encoding="utf-8"))
    bm25_base = json.loads((RUNS_10K_DIR / "bm25_base.json").read_text(encoding="utf-8"))
    bm25_qe = json.loads((RUNS_10K_DIR / "bm25_qe.json").read_text(encoding="utf-8"))

    titles_by_id: dict[str, str] = {}
    with CORPUS_10K_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                titles_by_id[str(rec["doc_id"])] = rec["title"]

    total_candidates = len(candidate_ids)
    pool_records = [cache[did] for did in candidate_ids if did in cache]

    source_counts = {"arxiv_html": 0, "ar5iv_html": 0, "none": 0}
    sec_counts = {"limitations": 0, "discussion": 0, "none": 0}
    sec_words: dict[str, list[int]] = {"limitations": [], "discussion": [], "none": []}

    for rec in pool_records:
        src = rec.get("source", "none")
        st = rec.get("section_type", "none")
        source_counts[src] = source_counts.get(src, 0) + 1
        sec_counts[st] = sec_counts.get(st, 0) + 1
        sec_words.setdefault(st, []).append(int(rec.get("word_count", 0)))

    lines: list[str] = []
    lines.append("# First-Stage Retrieval & Limitations Extraction Report\n")

    # 1. First-Stage Summary
    lines.append("## 1. First-Stage Summary")
    lines.append(f"- **Corpus documents indexed:** {stage1_stats['corpus_size']}")
    lines.append(f"- **BM25 indexing runtime:** {stage1_stats['index_runtime_seconds']:.2f}s")
    lines.append(f"- **20-query retrieval runtime (`bm25_base` + `bm25_qe` Top-100):** {stage1_stats['query_runtime_seconds']:.2f}s\n")
    lines.append("| `qid` | `short_name` | Top-10 Overlap | Top-50 Overlap |")
    lines.append("| --- | --- | ---: | ---: |")
    for row in stage1_stats["overlap_by_query"]:
        lines.append(
            f"| {row['qid']} | {row['short_name']} | {row['top10_overlap']} / 10 | {row['top50_overlap']} / 50 |"
        )
    lines.append("")

    # 2. Candidate Pool & HTML Extraction Coverage
    lines.append("## 2. Candidate Pool & HTML Extraction Coverage")
    lines.append(f"- **Unique candidate `doc_id`s (`bm25_base@50 ∪ bm25_qe@15`):** {total_candidates}")
    lines.append(f"- **HTML extraction runtime:** {fetch_runtime:.2f}s")
    lines.append("- **Breakdown by HTML source:**")
    for src in ("arxiv_html", "ar5iv_html", "none"):
        cnt = source_counts.get(src, 0)
        pct = (100.0 * cnt / total_candidates) if total_candidates else 0.0
        lines.append(f"  - `{src}`: {cnt} ({pct:.1f}%)")
    lines.append("- **Breakdown by `section_type`:**")
    for st in ("limitations", "discussion", "none"):
        cnt = sec_counts.get(st, 0)
        pct = (100.0 * cnt / total_candidates) if total_candidates else 0.0
        avg_wc = (sum(sec_words[st]) / len(sec_words[st])) if sec_words[st] else 0.0
        lines.append(f"  - `{st}`: {cnt} ({pct:.1f}%), avg word count = {avg_wc:.1f}")
    lines.append("")

    lines.append("### Per-Query BM25 Top-50 Extraction Coverage")
    lines.append("| `qid` | `short_name` | `limitations` | `discussion` | `none` |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for q in QUERIES_10K:
        qid = q["qid"]
        top50_ids = [r["doc_id"] for r in bm25_base[qid][:50]]
        c_lim = sum(1 for d in top50_ids if cache.get(d, {}).get("section_type") == "limitations")
        c_disc = sum(1 for d in top50_ids if cache.get(d, {}).get("section_type") == "discussion")
        c_none = 50 - c_lim - c_disc
        lines.append(f"| {qid} | {q['short_name']} | {c_lim} | {c_disc} | {c_none} |")
    lines.append("")

    # 3. Extraction & Retrieval Spot-Check
    lines.append("## 3. Extraction & Retrieval Spot-Check")
    lines.append("### Sample Extracted `limitations` Excerpts")
    lim_samples = [r for r in pool_records if r.get("section_type") == "limitations"][:3]
    for idx, rec in enumerate(lim_samples, start=1):
        did = rec["doc_id"]
        excerpt = " ".join(rec["section_text"].split()[:60])
        if len(rec["section_text"].split()) > 60:
            excerpt += "..."
        lines.append(
            f"{idx}. **`{did}`** — *{titles_by_id.get(did, '')}*\n"
            f"   - Source: `{rec['source']}` | Heading: `{rec['section_heading']}` ({rec['word_count']} words)\n"
            f"   - Excerpt: {excerpt}"
        )
    lines.append("")

    for qid, label in (("Q5", "Attention Faithfulness"), ("Q12", "LLM-as-a-Judge")):
        lines.append(f"### {qid} ({label}): Top-3 `bm25_base` vs. `bm25_qe`")
        lines.append("| Rank | `bm25_base` Title (`doc_id`) | `bm25_qe` Title (`doc_id`) |")
        lines.append("| ---: | --- | --- |")
        for rank_idx in range(3):
            b = bm25_base[qid][rank_idx]
            qe = bm25_qe[qid][rank_idx]
            b_str = f"{titles_by_id.get(b['doc_id'], '')} (`{b['doc_id']}`)"
            q_str = f"{titles_by_id.get(qe['doc_id'], '')} (`{qe['doc_id']}`)"
            lines.append(f"| {rank_idx + 1} | {b_str.replace('|', '\\|')} | {q_str.replace('|', '\\|')} |")
        lines.append("")

    STAGE2_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[fetch_limitations] Wrote report to {STAGE2_REPORT_PATH}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Limitations/Discussion sections for 10K candidate pool.")
    parser.add_argument("--force", action="store_true", help="Re-fetch even if doc_id is cached.")
    args = parser.parse_args()

    ensure_dirs_10k()
    bm25_base = json.loads((RUNS_10K_DIR / "bm25_base.json").read_text(encoding="utf-8"))
    bm25_qe = json.loads((RUNS_10K_DIR / "bm25_qe.json").read_text(encoding="utf-8"))

    # Deduplicated candidate pool: Top-50 from bm25_base U Top-15 from bm25_qe
    seen: set[str] = set()
    candidate_ids: list[str] = []
    for q in QUERIES_10K:
        qid = q["qid"]
        for item in bm25_base[qid][:50] + bm25_qe[qid][:15]:
            did = str(item["doc_id"])
            if did not in seen:
                seen.add(did)
                candidate_ids.append(did)

    print(f"[fetch_limitations] Unique candidate pool size: {len(candidate_ids)}")

    if args.force and LIMITATIONS_CACHE_PATH.exists():
        LIMITATIONS_CACHE_PATH.unlink()

    cache = load_cache()
    remaining = [did for did in candidate_ids if did not in cache]
    print(f"[fetch_limitations] Cached: {len(cache)}, Remaining to fetch: {len(remaining)}")

    t0 = time.perf_counter()
    if remaining:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        last_req_time = [0.0]
        consecutive_net_failures = 0

        with LIMITATIONS_CACHE_PATH.open("a", encoding="utf-8") as f:
            for idx, did in enumerate(remaining, start=1):
                rec = fetch_html_for_doc(session, did, last_req_time)
                if rec["http_status"] == 0:
                    consecutive_net_failures += 1
                    if consecutive_net_failures >= 5:
                        raise RuntimeError(
                            "5 consecutive network failures (http_status=0); aborting HTML fetch."
                        )
                else:
                    consecutive_net_failures = 0
                cache[did] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()

                if idx % 100 == 0 or idx == len(remaining):
                    elapsed = time.perf_counter() - t0
                    print(f"[fetch_limitations] Processed {idx}/{len(remaining)} ({elapsed:.1f}s elapsed)")

    fetch_runtime = time.perf_counter() - t0
    generate_segment2_report(candidate_ids, cache, fetch_runtime)


if __name__ == "__main__":
    main()
