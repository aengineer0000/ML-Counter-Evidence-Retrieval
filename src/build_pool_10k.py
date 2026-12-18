"""Build 100%-pooled depth-10 blind grading CSV and generate NLI & pool report."""

import csv
import json
import random
from typing import Any

import numpy as np
import pandas as pd

from config_10k import (
    BLIND_POOL_10K_PATH,
    CORPUS_10K_PATH,
    LIMITATIONS_CACHE_PATH,
    POOL_DEPTH_10K,
    QUERIES_10K,
    RANDOM_SEED_10K,
    RUNS_10K_DIR,
    STAGE3_REPORT_PATH,
    ensure_dirs_10k,
)

EXCERPT_MAX_WORDS = 150


def load_jsonl_map(path) -> dict[str, dict[str, Any]]:
    """Load JSONL keyed by string doc_id."""
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                did = str(rec["doc_id"])
                rec["doc_id"] = did
                out[did] = rec
    return out


def make_excerpt(text: str, max_words: int = EXCERPT_MAX_WORDS) -> str:
    """Truncate text cleanly to max_words."""
    if not text:
        return ""
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


def write_segment3_report(
    nli_scores_store: dict[str, Any],
    bm25_base: dict[str, list[dict[str, Any]]],
    bm25_abs_hyb: dict[str, list[dict[str, Any]]],
    bm25_lim_hyb: dict[str, list[dict[str, Any]]],
    pool_stats: list[dict[str, Any]],
    corpus_10k: dict[str, dict[str, Any]],
) -> None:
    """Write reports_10k/segment3_stage2_pool.md."""
    raw_abs_vals: list[float] = []
    cal_abs_vals: list[float] = []
    raw_full_vals: list[float] = []
    cal_full_vals: list[float] = []

    for q in QUERIES_10K:
        for item in nli_scores_store["queries"][q["qid"]]:
            raw_abs_vals.append(float(item["raw_p_contra_abs"]))
            cal_abs_vals.append(float(item["cal_p_contra_abs"]))
            raw_full_vals.append(float(item["raw_p_contra_full"]))
            cal_full_vals.append(float(item["cal_p_contra_full"]))

    # Trigger source diagnostic across 200 Top-10 slots of bm25_nli_lim_hybrid
    trig_counts = {"abstract": 0, "limitations": 0, "discussion": 0}
    sec_beat_examples: list[dict[str, Any]] = []
    for q in QUERIES_10K:
        qid = q["qid"]
        for item in bm25_lim_hyb[qid][:POOL_DEPTH_10K]:
            src = item["trigger_source"]
            trig_counts[src] = trig_counts.get(src, 0) + 1
            if src in {"limitations", "discussion"}:
                sec_beat_examples.append(
                    {
                        "qid": qid,
                        "short_name": q["short_name"],
                        "rank": item["rank"],
                        "doc_id": item["doc_id"],
                        "title": corpus_10k[item["doc_id"]]["title"],
                        "section_type": src,
                        "cal_p_contra": item["cal_p_contra"],
                        "trigger_sentence": item["trigger_sentence"],
                    }
                )

    total_slots = len(QUERIES_10K) * POOL_DEPTH_10K
    # Prefer showing limitations examples first, then discussion if needed
    lim_first = sorted(
        sec_beat_examples,
        key=lambda x: (0 if x["section_type"] == "limitations" else 1, x["rank"], -x["cal_p_contra"]),
    )
    chosen_examples = lim_first[:3]

    lines: list[str] = []
    lines.append("# Sentence-Level NLI Re-Ranking & Blind Pool Report\n")

    # 1. NLI Runtime & Calibration Summary
    lines.append("## 1. NLI Runtime & Calibration Summary")
    lines.append(f"- **Model:** `{nli_scores_store['model']}` (`device=\"cpu\"`, `max_length={nli_scores_store['max_length']}`)")
    lines.append(f"- **Resolved `id2label`:** `{nli_scores_store['id2label']}` | **`contra_idx`:** `{nli_scores_store['contra_idx']}`")
    lines.append(f"- **Total NLI inference runtime:** {nli_scores_store['runtime_seconds']:.2f}s")
    lines.append(
        f"- **Sentences scored:** {nli_scores_store['total_abs_sentences']} abstract sentences + "
        f"{nli_scores_store['total_sec_sentences']} section sentences "
        f"({nli_scores_store['total_abs_sentences'] + nli_scores_store['total_sec_sentences']} total)\n"
    )
    lines.append("| Scope & Temperature | Mean `p_contra` | Median `p_contra` | Max `p_contra` |")
    lines.append("| --- | ---: | ---: | ---: |")
    for label, vals in (
        ("Abstract-Only Raw (`T=1.0`)", raw_abs_vals),
        ("Abstract-Only Calibrated (`T=2.0`)", cal_abs_vals),
        ("Abstract+Section Raw (`T=1.0`)", raw_full_vals),
        ("Abstract+Section Calibrated (`T=2.0`)", cal_full_vals),
    ):
        arr = np.asarray(vals, dtype=float)
        lines.append(f"| {label} | {np.mean(arr):.4f} | {np.median(arr):.4f} | {np.max(arr):.4f} |")
    lines.append("")

    # 2. Trigger Source Diagnostic (bm25_nli_lim_hybrid Top-10)
    lines.append("## 2. Trigger Source Diagnostic (`bm25_nli_lim_hybrid` Top-10)")
    lines.append(f"- **Total Top-10 slots across 20 queries:** {total_slots}")
    for src in ("abstract", "limitations", "discussion"):
        cnt = trig_counts.get(src, 0)
        pct = 100.0 * cnt / total_slots if total_slots else 0.0
        lines.append(f"  - `{src}`: {cnt} ({pct:.1f}%)")
    lines.append("\n### Examples Where `limitations` / `discussion` Beat Abstract")
    for idx, ex in enumerate(chosen_examples, start=1):
        lines.append(
            f"{idx}. **{ex['qid']} ({ex['short_name']}) — Rank #{ex['rank']} | `{ex['doc_id']}`** — *{ex['title']}*\n"
            f"   - `section_type`: `{ex['section_type']}` | `cal_p_contra`: `{ex['cal_p_contra']:.4f}`\n"
            f"   - `full_trigger_sentence`: \"{ex['trigger_sentence']}\""
        )
    lines.append("")

    # 3. Depth-10 Pool & Overlap Table (Q1-Q20)
    lines.append("## 3. Depth-10 Pool & Overlap Table (Q1–Q20)")
    lines.append(
        "| `qid` | `short_name` | Unique Docs | Carried Over | Ungraded | Overlap (`base` vs `abs_hyb`) | Overlap (`abs_hyb` vs `lim_hyb`) |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    tot_unique = 0
    tot_carried = 0
    tot_ungraded = 0
    tot_ov_ba = 0
    tot_ov_al = 0
    for row in pool_stats:
        tot_unique += row["unique_docs"]
        tot_carried += row["carried_over"]
        tot_ungraded += row["ungraded"]
        tot_ov_ba += row["overlap_base_abs"]
        tot_ov_al += row["overlap_abs_lim"]
        lines.append(
            f"| {row['qid']} | {row['short_name']} | {row['unique_docs']} | {row['carried_over']} | "
            f"{row['ungraded']} | {row['overlap_base_abs']} / 10 | {row['overlap_abs_lim']} / 10 |"
        )
    lines.append(
        f"| **Total** | — | **{tot_unique}** | **{tot_carried}** | **{tot_ungraded}** | "
        f"**{tot_ov_ba} / 200** | **{tot_ov_al} / 200** |"
    )
    lines.append("")

    # 4. Calibration Sanity Spot-Check (Q2 and Q12)
    lines.append("## 4. Calibration Sanity Spot-Check (Q2 and Q12)")
    for qid, label in (("Q2", "DPO vs PPO"), ("Q12", "LLM-as-a-Judge")):
        lines.append(f"\n### {qid} ({label})")
        for sys_label, sys_run in (
            ("`bm25_nli_abs_hybrid` Top-3", bm25_abs_hyb[qid]),
            ("`bm25_nli_lim_hybrid` Top-3", bm25_lim_hyb[qid]),
        ):
            lines.append(f"#### {sys_label}")
            lines.append("| Rank | `doc_id` | Title | `bm25_rank` | `cal_p_contra` | `trigger_source` | `trigger_sentence` |")
            lines.append("| ---: | --- | --- | ---: | ---: | --- | --- |")
            for item in sys_run[:3]:
                did = item["doc_id"]
                title_clean = corpus_10k[did]["title"].replace("|", "\\|")
                trig_clean = item["trigger_sentence"].replace("|", "\\|")
                lines.append(
                    f"| {item['rank']} | `{did}` | {title_clean} | {item['bm25_rank']} | "
                    f"{item['cal_p_contra']:.4f} | `{item['trigger_source']}` | {trig_clean} |"
                )

    STAGE3_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[build_pool_10k] Wrote report to {STAGE3_REPORT_PATH}.")


def main() -> None:
    ensure_dirs_10k()

    corpus_10k = load_jsonl_map(CORPUS_10K_PATH)
    lim_by_id = load_jsonl_map(LIMITATIONS_CACHE_PATH)

    bm25_base = json.loads((RUNS_10K_DIR / "bm25_base.json").read_text(encoding="utf-8"))
    bm25_qe = json.loads((RUNS_10K_DIR / "bm25_qe.json").read_text(encoding="utf-8"))
    bm25_abs_hyb = json.loads((RUNS_10K_DIR / "bm25_nli_abs_hybrid.json").read_text(encoding="utf-8"))
    bm25_lim_hyb = json.loads((RUNS_10K_DIR / "bm25_nli_lim_hybrid.json").read_text(encoding="utf-8"))
    nli_scores_store = json.loads((RUNS_10K_DIR / "nli_scores_10k.json").read_text(encoding="utf-8"))

    rng = random.Random(RANDOM_SEED_10K)

    pool_rows: list[dict[str, str]] = []
    pool_stats: list[dict[str, Any]] = []

    for q in QUERIES_10K:
        qid = q["qid"]
        top_base = [str(r["doc_id"]) for r in bm25_base[qid][:POOL_DEPTH_10K]]
        top_qe = [str(r["doc_id"]) for r in bm25_qe[qid][:POOL_DEPTH_10K]]
        top_abs = [str(r["doc_id"]) for r in bm25_abs_hyb[qid][:POOL_DEPTH_10K]]
        top_lim = [str(r["doc_id"]) for r in bm25_lim_hyb[qid][:POOL_DEPTH_10K]]

        unique_ids = list(dict.fromkeys(top_base + top_qe + top_abs + top_lim))
        rng.shuffle(unique_ids)

        carried_cnt = 0
        ungraded_cnt = 0
        for did in unique_ids:
            doc = corpus_10k[did]
            lim = lim_by_id.get(did, {})
            sec_type = str(lim.get("section_type", "none"))
            excerpt = make_excerpt(lim.get("section_text", ""), EXCERPT_MAX_WORDS) if sec_type != "none" else ""

            pool_rows.append(
                {
                    "qid": qid,
                    "short_name": q["short_name"],
                    "search_query": q["search_query"],
                    "doc_id": did,
                    "title": doc["title"],
                    "abstract": doc["abstract"],
                    "section_type": sec_type,
                    "limitations_excerpt": excerpt,
                    "grade": "",
                    "notes": "",
                    "grade_source": "ungraded",
                }
            )
            ungraded_cnt += 1

        pool_stats.append(
            {
                "qid": qid,
                "short_name": q["short_name"],
                "unique_docs": len(unique_ids),
                "carried_over": carried_cnt,
                "ungraded": ungraded_cnt,
                "overlap_base_abs": len(set(top_base) & set(top_abs)),
                "overlap_abs_lim": len(set(top_abs) & set(top_lim)),
            }
        )

    fieldnames = [
        "qid",
        "short_name",
        "search_query",
        "doc_id",
        "title",
        "abstract",
        "section_type",
        "limitations_excerpt",
        "grade",
        "notes",
        "grade_source",
    ]
    with BLIND_POOL_10K_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(pool_rows)

    print(
        f"[build_pool_10k] Wrote {len(pool_rows)} rows to {BLIND_POOL_10K_PATH} "
        f"(carried_over={sum(r['carried_over'] for r in pool_stats)}, "
        f"ungraded={sum(r['ungraded'] for r in pool_stats)})."
    )

    write_segment3_report(
        nli_scores_store=nli_scores_store,
        bm25_base=bm25_base,
        bm25_abs_hyb=bm25_abs_hyb,
        bm25_lim_hyb=bm25_lim_hyb,
        pool_stats=pool_stats,
        corpus_10k=corpus_10k,
    )


if __name__ == "__main__":
    main()
