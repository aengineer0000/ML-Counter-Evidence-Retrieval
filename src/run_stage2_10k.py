"""Calibrated sentence-level MaxP NLI re-ranking (Abstract-Only vs. Abstract+Limitations)."""

import json
import re
import time
from typing import Any

import numpy as np
from scipy.special import softmax
from sentence_transformers import CrossEncoder

from config_10k import (
    CORPUS_10K_PATH,
    LIMITATIONS_CACHE_PATH,
    MIN_SENTENCE_CHARS,
    MIN_TITLE_CHARS,
    NLI_BATCH_SIZE,
    NLI_MAX_LENGTH,
    NLI_MODEL_NAME,
    NLI_TEMPERATURE,
    QUERIES_10K,
    RUNS_10K_DIR,
    ensure_dirs_10k,
)

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def load_corpus_map() -> dict[str, dict[str, Any]]:
    """Load corpus_10k.jsonl keyed by string doc_id."""
    docs: dict[str, dict[str, Any]] = {}
    with CORPUS_10K_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                did = str(rec["doc_id"])
                rec["doc_id"] = did
                docs[did] = rec
    return docs


def load_limitations_map() -> dict[str, dict[str, Any]]:
    """Load limitations_cache.jsonl keyed by string doc_id."""
    cache: dict[str, dict[str, Any]] = {}
    with LIMITATIONS_CACHE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                did = str(rec["doc_id"])
                rec["doc_id"] = did
                cache[did] = rec
    return cache


def resolve_contra_idx(id2label: dict[Any, str]) -> int:
    """Dynamically inspect id2label to resolve the contradiction class index."""
    for idx, label in id2label.items():
        if "contradict" in str(label).strip().lower():
            return int(idx)
    raise ValueError(f"Could not resolve contradiction index from id2label={id2label}")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences >= MIN_SENTENCE_CHARS."""
    if not text:
        return []
    parts = SENT_SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if len(p.strip()) >= MIN_SENTENCE_CHARS]


def build_candidate_sentences(
    doc: dict[str, Any], lim_rec: dict[str, Any] | None
) -> tuple[list[tuple[str, str]], str]:
    """Build tagged (sentence, source) list for a candidate document."""
    tagged: list[tuple[str, str]] = []
    title = (doc.get("title") or "").strip()
    abstract = (doc.get("abstract") or "").strip()

    if len(title) >= MIN_TITLE_CHARS:
        tagged.append((title, "abstract"))

    for sent in split_sentences(abstract):
        tagged.append((sent, "abstract"))

    # Guarantee at least one abstract sentence even if title<50 and abstract has no >=30 char splits
    if not tagged:
        fallback = abstract if abstract else title
        if fallback:
            tagged.append((fallback, "abstract"))

    sec_type = "none"
    if lim_rec is not None:
        raw_sec_type = str(lim_rec.get("section_type", "none"))
        sec_text = (lim_rec.get("section_text") or "").strip()
        if raw_sec_type in {"limitations", "discussion"} and sec_text:
            sec_sents = split_sentences(sec_text)
            if sec_sents:
                sec_type = raw_sec_type
                for sent in sec_sents:
                    tagged.append((sent, raw_sec_type))

    return tagged, sec_type


def save_json(path, payload: Any) -> None:
    """Write JSON atomically."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def main() -> None:
    ensure_dirs_10k()
    t_start = time.perf_counter()

    docs_by_id = load_corpus_map()
    lim_by_id = load_limitations_map()
    bm25_base = json.loads((RUNS_10K_DIR / "bm25_base.json").read_text(encoding="utf-8"))

    print(f"[run_stage2_10k] Loading {NLI_MODEL_NAME} on CPU (max_length={NLI_MAX_LENGTH})...")
    nli_model = CrossEncoder(NLI_MODEL_NAME, device="cpu", max_length=NLI_MAX_LENGTH)
    id2label = {str(k): str(v) for k, v in dict(nli_model.model.config.id2label).items()}
    contra_idx = resolve_contra_idx(nli_model.model.config.id2label)
    print(f"[run_stage2_10k] id2label = {id2label} | contra_idx = {contra_idx}")

    nli_scores_store: dict[str, Any] = {
        "model": NLI_MODEL_NAME,
        "max_length": NLI_MAX_LENGTH,
        "temperature": NLI_TEMPERATURE,
        "id2label": id2label,
        "contra_idx": contra_idx,
        "total_abs_sentences": 0,
        "total_sec_sentences": 0,
        "runtime_seconds": 0.0,
        "queries": {},
    }

    run_maxp_raw: dict[str, list[dict[str, Any]]] = {}
    run_uncal_hybrid: dict[str, list[dict[str, Any]]] = {}
    run_abs_hybrid: dict[str, list[dict[str, Any]]] = {}
    run_lim_hybrid: dict[str, list[dict[str, Any]]] = {}

    total_abs_sents = 0
    total_sec_sents = 0

    for q_idx, q in enumerate(QUERIES_10K, start=1):
        q_t0 = time.perf_counter()
        qid = q["qid"]
        hypothesis = q["claim_hypothesis"]
        candidates = bm25_base[qid][:50]

        max_bm25 = max((float(c["score"]) for c in candidates), default=0.0)

        pairs: list[tuple[str, str]] = []
        cand_meta: list[dict[str, Any]] = []

        for c in candidates:
            did = str(c["doc_id"])
            doc = docs_by_id[did]
            lim_rec = lim_by_id.get(did)
            tagged_sents, sec_type = build_candidate_sentences(doc, lim_rec)

            start_i = len(pairs)
            for sent_text, _src in tagged_sents:
                pairs.append((sent_text, hypothesis))
            end_i = len(pairs)

            n_abs = sum(1 for _, s in tagged_sents if s == "abstract")
            n_sec = len(tagged_sents) - n_abs
            total_abs_sents += n_abs
            total_sec_sents += n_sec

            bm25_score = float(c["score"])
            bm25_norm = (bm25_score / max_bm25) if max_bm25 > 0.0 else 0.0

            cand_meta.append(
                {
                    "doc_id": did,
                    "bm25_rank": int(c["rank"]),
                    "bm25_score": bm25_score,
                    "bm25_norm": bm25_norm,
                    "section_type": sec_type,
                    "tagged_sents": tagged_sents,
                    "start_i": start_i,
                    "end_i": end_i,
                    "num_abs_sentences": n_abs,
                    "num_sec_sentences": n_sec,
                }
            )

        logits = np.asarray(
            nli_model.predict(pairs, batch_size=NLI_BATCH_SIZE, apply_softmax=False),
            dtype=float,
        )
        raw_probs = softmax(logits, axis=1)[:, contra_idx]
        cal_probs = softmax(logits / NLI_TEMPERATURE, axis=1)[:, contra_idx]

        query_candidates_out: list[dict[str, Any]] = []
        for cm in cand_meta:
            s_i, e_i = cm["start_i"], cm["end_i"]
            tagged_sents = cm["tagged_sents"]
            doc_raw = raw_probs[s_i:e_i]
            doc_cal = cal_probs[s_i:e_i]

            abs_indices = [i for i, (_, src) in enumerate(tagged_sents) if src == "abstract"]
            abs_raw_vals = doc_raw[abs_indices]
            abs_cal_vals = doc_cal[abs_indices]

            best_abs_local = abs_indices[int(np.argmax(abs_cal_vals))]
            raw_p_abs = float(np.max(abs_raw_vals))
            cal_p_abs = float(np.max(abs_cal_vals))
            abs_trigger = tagged_sents[best_abs_local][0]

            best_full_idx = int(np.argmax(doc_cal))
            raw_p_full = float(np.max(doc_raw))
            cal_p_full = float(np.max(doc_cal))
            full_trigger, full_source = tagged_sents[best_full_idx]

            bm25_norm = cm["bm25_norm"]
            uncal_hyb = 0.30 * bm25_norm + 0.70 * raw_p_abs
            abs_hyb = 0.45 * bm25_norm + 0.55 * cal_p_abs
            lim_hyb = 0.45 * bm25_norm + 0.55 * cal_p_full

            query_candidates_out.append(
                {
                    "doc_id": cm["doc_id"],
                    "bm25_rank": cm["bm25_rank"],
                    "bm25_score": round(cm["bm25_score"], 6),
                    "bm25_norm": round(bm25_norm, 6),
                    "section_type": cm["section_type"],
                    "num_abs_sentences": cm["num_abs_sentences"],
                    "num_sec_sentences": cm["num_sec_sentences"],
                    "raw_p_contra_abs": round(raw_p_abs, 6),
                    "cal_p_contra_abs": round(cal_p_abs, 6),
                    "abs_trigger_sentence": abs_trigger,
                    "raw_p_contra_full": round(raw_p_full, 6),
                    "cal_p_contra_full": round(cal_p_full, 6),
                    "full_trigger_sentence": full_trigger,
                    "full_trigger_source": full_source,
                    "score_uncal_hybrid": round(uncal_hyb, 6),
                    "score_abs_hybrid": round(abs_hyb, 6),
                    "score_lim_hybrid": round(lim_hyb, 6),
                }
            )

        nli_scores_store["queries"][qid] = query_candidates_out

        # Build the 4 ranked runs (deterministic tie-break by bm25_rank ascending)
        s_raw = sorted(
            query_candidates_out, key=lambda x: (-x["raw_p_contra_abs"], x["bm25_rank"])
        )
        run_maxp_raw[qid] = [
            {
                "doc_id": x["doc_id"],
                "rank": r,
                "score": x["raw_p_contra_abs"],
                "bm25_rank": x["bm25_rank"],
                "bm25_score": x["bm25_score"],
                "raw_p_contra_abs": x["raw_p_contra_abs"],
                "trigger_sentence": x["abs_trigger_sentence"],
            }
            for r, x in enumerate(s_raw, start=1)
        ]

        s_uncal = sorted(
            query_candidates_out, key=lambda x: (-x["score_uncal_hybrid"], x["bm25_rank"])
        )
        run_uncal_hybrid[qid] = [
            {
                "doc_id": x["doc_id"],
                "rank": r,
                "score": x["score_uncal_hybrid"],
                "bm25_rank": x["bm25_rank"],
                "bm25_score": x["bm25_score"],
                "raw_p_contra_abs": x["raw_p_contra_abs"],
                "trigger_sentence": x["abs_trigger_sentence"],
            }
            for r, x in enumerate(s_uncal, start=1)
        ]

        s_abs = sorted(
            query_candidates_out, key=lambda x: (-x["score_abs_hybrid"], x["bm25_rank"])
        )
        run_abs_hybrid[qid] = [
            {
                "doc_id": x["doc_id"],
                "rank": r,
                "score": x["score_abs_hybrid"],
                "bm25_rank": x["bm25_rank"],
                "bm25_score": x["bm25_score"],
                "cal_p_contra": x["cal_p_contra_abs"],
                "trigger_source": "abstract",
                "trigger_sentence": x["abs_trigger_sentence"],
            }
            for r, x in enumerate(s_abs, start=1)
        ]

        s_lim = sorted(
            query_candidates_out, key=lambda x: (-x["score_lim_hybrid"], x["bm25_rank"])
        )
        run_lim_hybrid[qid] = [
            {
                "doc_id": x["doc_id"],
                "rank": r,
                "score": x["score_lim_hybrid"],
                "bm25_rank": x["bm25_rank"],
                "bm25_score": x["bm25_score"],
                "cal_p_contra": x["cal_p_contra_full"],
                "section_type": x["section_type"],
                "trigger_source": x["full_trigger_source"],
                "trigger_sentence": x["full_trigger_sentence"],
            }
            for r, x in enumerate(s_lim, start=1)
        ]

        q_elapsed = time.perf_counter() - q_t0
        print(
            f"[run_stage2_10k] [{q_idx:02d}/20] {qid} ({q['short_name']}): "
            f"scored {len(pairs)} sents in {q_elapsed:.1f}s"
        )

    total_runtime = time.perf_counter() - t_start
    nli_scores_store["total_abs_sentences"] = total_abs_sents
    nli_scores_store["total_sec_sentences"] = total_sec_sents
    nli_scores_store["runtime_seconds"] = round(total_runtime, 2)

    save_json(RUNS_10K_DIR / "nli_scores_10k.json", nli_scores_store)
    save_json(RUNS_10K_DIR / "bm25_nli_maxp_raw.json", run_maxp_raw)
    save_json(RUNS_10K_DIR / "bm25_nli_uncal_hybrid.json", run_uncal_hybrid)
    save_json(RUNS_10K_DIR / "bm25_nli_abs_hybrid.json", run_abs_hybrid)
    save_json(RUNS_10K_DIR / "bm25_nli_lim_hybrid.json", run_lim_hybrid)

    print(
        f"[run_stage2_10k] Done in {total_runtime:.2f}s | "
        f"abs_sents={total_abs_sents}, sec_sents={total_sec_sents}"
    )


if __name__ == "__main__":
    main()
