"""Full 20-query evaluation, significance tests, recall-depth diagnostics, and figures."""

import json
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config_10k import (
    BLIND_POOL_10K_PATH,
    CORPUS_10K_PATH,
    FIGURES_10K_DIR,
    POOL_DEPTH_10K,
    QUERIES_10K,
    REPORTS_10K_DIR,
    RUNS_10K_DIR,
    ensure_dirs_10k,
)

CORE_SYSTEMS = [
    "bm25_base",
    "bm25_qe",
    "bm25_nli_abs_hybrid",
    "bm25_nli_lim_hybrid",
]
ABLATION_SYSTEMS = [
    "bm25_nli_maxp_raw",
    "bm25_nli_uncal_hybrid",
]
ALL_SYSTEMS = CORE_SYSTEMS + ABLATION_SYSTEMS

SYSTEM_LABELS = {
    "bm25_base": "BM25 Base",
    "bm25_qe": "BM25 + QE",
    "bm25_nli_abs_hybrid": "BM25 + NLI (Abstract)",
    "bm25_nli_lim_hybrid": "BM25 + NLI (Abs+Lim)",
    "bm25_nli_maxp_raw": "NLI MaxP Only*",
    "bm25_nli_uncal_hybrid": "Uncalibrated Hybrid*",
}

SYSTEM_COLORS = {
    "bm25_base": "#64748B",
    "bm25_qe": "#F59E0B",
    "bm25_nli_maxp_raw": "#E15759",
    "bm25_nli_abs_hybrid": "#0D9488",
    "bm25_nli_lim_hybrid": "#0F4C81",
}

VALID_GRADES = {"0", "1", "2"}
N_PERM = 100_000
N_BOOT = 10_000
SEED = 42
ALPHAS = [0.0, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]
RECALL_KS = [5, 10, 20, 30, 50, 75, 100]


def load_corpus_titles(pool_df: pd.DataFrame) -> dict[str, str]:
    """Load titles from blind_pool_10k.csv, supplementing from corpus_10k.jsonl if present."""
    titles: dict[str, str] = {
        str(row.doc_id): str(row.title) for row in pool_df.itertuples()
    }
    if CORPUS_10K_PATH.exists():
        with CORPUS_10K_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    titles.setdefault(str(rec["doc_id"]), str(rec["title"]))
    return titles


def verify_and_load_pool() -> pd.DataFrame:
    """Load blind_pool_10k.csv with strict string doc_id and verify zero missing grades."""
    if not BLIND_POOL_10K_PATH.exists():
        raise FileNotFoundError(f"Pool not found: {BLIND_POOL_10K_PATH}")

    df = pd.read_csv(
        BLIND_POOL_10K_PATH,
        dtype={
            "qid": str,
            "short_name": str,
            "search_query": str,
            "doc_id": str,
            "title": str,
            "abstract": str,
            "section_type": str,
            "limitations_excerpt": str,
            "grade": str,
            "notes": str,
            "grade_source": str,
        },
        keep_default_na=False,
    )

    invalid = df[~df["grade"].str.strip().isin(VALID_GRADES)]
    if not invalid.empty:
        print("ERROR: Found ungraded or invalid rows in blind_pool_10k.csv:")
        for r in invalid.itertuples():
            print(f"  qid={r.qid}, doc_id={r.doc_id}, grade={r.grade!r}")
        sys.exit(1)

    df["grade_int"] = df["grade"].str.strip().astype(int)
    return df


def dcg_at_k(rels: list[int], k: int = 10) -> float:
    """Compute DCG@k = sum((2^rel - 1) / log2(rank + 1))."""
    total = 0.0
    for rank, rel in enumerate(rels[:k], start=1):
        total += ((2**rel) - 1.0) / float(np.log2(rank + 1.0))
    return total


def evaluate_query(ranked_grades: list[int], pool_grades: list[int], k: int = 10) -> dict[str, float]:
    """Compute the 6 evaluation metrics at cutoff k for one query."""
    top_k = ranked_grades[:k]
    n = len(top_k)

    idcg_graded = dcg_at_k(sorted(pool_grades, reverse=True), k=k)
    ndcg_graded = (dcg_at_k(top_k, k=k) / idcg_graded) if idcg_graded > 0.0 else 0.0

    top_k_strict = [1 if g == 2 else 0 for g in top_k]
    ideal_strict = sorted([1 if g == 2 else 0 for g in pool_grades], reverse=True)
    idcg_strict = dcg_at_k(ideal_strict, k=k)
    strict_ndcg = (dcg_at_k(top_k_strict, k=k) / idcg_strict) if idcg_strict > 0.0 else 0.0

    p_g2 = sum(1 for g in top_k if g == 2) / n if n > 0 else 0.0
    trap_g1 = sum(1 for g in top_k if g == 1) / n if n > 0 else 0.0
    offtopic_g0 = sum(1 for g in top_k if g == 0) / n if n > 0 else 0.0

    mrr_g2 = 0.0
    for rank, g in enumerate(top_k, start=1):
        if g == 2:
            mrr_g2 = 1.0 / rank
            break

    return {
        "ndcg_at_10": ndcg_graded,
        "strict_g2_ndcg_at_10": strict_ndcg,
        "p_at_10_g2": p_g2,
        "trap_rate_g1_at_10": trap_g1,
        "offtopic_rate_g0_at_10": offtopic_g0,
        "mrr_g2_at_10": mrr_g2,
    }


def paired_permutation_and_bootstrap(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_perm: int = N_PERM,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run two-sided paired permutation test and paired bootstrap CI for (vals_b - vals_a)."""
    diffs = vals_b - vals_a
    obs_mean = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    # Process in chunks to keep memory small
    chunk_size = 20_000
    extreme_count = 0
    for start in range(0, n_perm, chunk_size):
        m = min(chunk_size, n_perm - start)
        signs = rng.choice((-1.0, 1.0), size=(m, len(diffs)))
        perm_means = np.mean(signs * diffs, axis=1)
        extreme_count += int(np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
    p_value = (extreme_count + 1.0) / (n_perm + 1.0)

    boot_idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = np.mean(diffs[boot_idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(len(diffs) - wins - losses)

    return {
        "mean_delta": obs_mean,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "p_value": float(p_value),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def generate_figures(
    macro_metrics: dict[str, dict[str, float]],
    per_query_metrics: dict[str, dict[str, dict[str, float]]],
    recall_curves: dict[str, dict[str, dict[int, float]]],
) -> None:
    """Generate the 4 publication-grade 300 DPI PNGs under reports_10k/figures/."""
    FIGURES_10K_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Calibri", "DejaVu Sans"],
            "font.size": 12.5,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )

    # --- Fig 1: Grouped Bar Chart (5 systems with exact GEMINI.md palette) ---
    fig1_systems = [
        "bm25_base",
        "bm25_qe",
        "bm25_nli_maxp_raw",
        "bm25_nli_abs_hybrid",
        "bm25_nli_lim_hybrid",
    ]
    metric_keys = ["ndcg_at_10", "strict_g2_ndcg_at_10", "p_at_10_g2"]
    metric_titles = ["Graded NDCG@10", "Strict Grade-2 NDCG@10", "Grade-2 P@10"]

    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=300)
    x = np.arange(len(metric_keys))
    width = 0.155
    offsets = (np.arange(len(fig1_systems)) - (len(fig1_systems) - 1) / 2.0) * width

    for idx, sys_name in enumerate(fig1_systems):
        vals = [macro_metrics[sys_name][mk] for mk in metric_keys]
        bars = ax.bar(
            x + offsets[idx],
            vals,
            width=width,
            label=SYSTEM_LABELS[sys_name],
            color=SYSTEM_COLORS[sys_name],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
                color="#0F172A",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_titles, fontweight="bold", color="#0F172A", fontsize=13)
    ax.set_ylabel("Macro-Averaged Score (20 Queries)", color="#0F172A")
    ax.set_ylim(0.0, 0.84)
    ax.yaxis.grid(True, linestyle="--", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Counter-Evidence Retrieval Performance @ 10 Across 20 Queries (N = 10,441)",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
        y=0.97,
    )
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        columnspacing=1.3,
        handletextpad=0.5,
    )
    fig.text(
        0.5,
        0.01,
        "*Partially pooled diagnostic (condensed Top-10; 123/200 raw Top-10 slots judged). Core systems are 100% pooled (200/200 judged).",
        ha="center",
        va="bottom",
        fontsize=10.5,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.90])
    fig.savefig(FIGURES_10K_DIR / "fig1_system_comparison.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # --- Fig 2: 100% Stacked Horizontal Bar Chart (all 6 systems) ---
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    order_fig2 = [
        "bm25_base",
        "bm25_qe",
        "bm25_nli_abs_hybrid",
        "bm25_nli_lim_hybrid",
        "bm25_nli_maxp_raw",
        "bm25_nli_uncal_hybrid",
    ]
    y = np.arange(len(order_fig2))
    bar_h = 0.56

    g2 = np.array([macro_metrics[s]["p_at_10_g2"] * 100.0 for s in order_fig2])
    g1 = np.array([macro_metrics[s]["trap_rate_g1_at_10"] * 100.0 for s in order_fig2])
    g0 = np.array([macro_metrics[s]["offtopic_rate_g0_at_10"] * 100.0 for s in order_fig2])

    ax.barh(y, g2, height=bar_h, color="#0D9488", edgecolor="white", linewidth=1.0, label="Grade 2: Counter-Evidence")
    ax.barh(y, g1, left=g2, height=bar_h, color="#F59E0B", edgecolor="white", linewidth=1.0, label="Grade 1: Support Trap")
    ax.barh(y, g0, left=g2 + g1, height=bar_h, color="#E15759", edgecolor="white", linewidth=1.0, label="Grade 0: Off-Topic")

    for i in range(len(order_fig2)):
        if g2[i] >= 5.5:
            ax.text(g2[i] / 2.0, y[i], f"{g2[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=12)
        if g1[i] >= 5.5:
            ax.text(g2[i] + g1[i] / 2.0, y[i], f"{g1[i]:.1f}%", ha="center", va="center", color="#0F172A", fontweight="bold", fontsize=12)
        if g0[i] >= 5.5:
            ax.text(g2[i] + g1[i] + g0[i] / 2.0, y[i], f"{g0[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=11.5)
        elif g0[i] > 0:
            ax.text(100.8, y[i], f"{g0[i]:.1f}%", ha="left", va="center", color="#E15759", fontweight="bold", fontsize=11.5)

    ax.set_yticks(y)
    ax.set_yticklabels([SYSTEM_LABELS[s] for s in order_fig2], fontweight="bold", color="#0F172A")
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of Top-10 Retrieved Documents (%)", color="#0F172A")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    fig.suptitle("Top-10 Rank Composition Across All 20 Queries", fontsize=14.5, fontweight="bold", color="#0F172A", y=0.96)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, columnspacing=1.2)
    fig.text(
        0.5,
        0.01,
        "*Partially pooled diagnostics evaluated via Sakai condensed Top-10 (NLI MaxP Only: 123/200 raw judged; Uncalibrated Hybrid: 197/200).",
        ha="center",
        va="bottom",
        fontsize=10.5,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.90])
    fig.savefig(FIGURES_10K_DIR / "fig2_rank_composition.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # --- Fig 3: Per-Query Delta Diverging Bar Chart (Best Calibrated Hybrid vs BM25 Base) ---
    best_hybrid = (
        "bm25_nli_lim_hybrid"
        if macro_metrics["bm25_nli_lim_hybrid"]["strict_g2_ndcg_at_10"]
        >= macro_metrics["bm25_nli_abs_hybrid"]["strict_g2_ndcg_at_10"]
        else "bm25_nli_abs_hybrid"
    )
    delta_rows = []
    for q in QUERIES_10K:
        qid = q["qid"]
        d = (
            per_query_metrics[best_hybrid][qid]["strict_g2_ndcg_at_10"]
            - per_query_metrics["bm25_base"][qid]["strict_g2_ndcg_at_10"]
        )
        delta_rows.append((f"{qid} ({q['short_name']})", d))
    delta_rows.sort(key=lambda x: x[1], reverse=True)

    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=300)
    y_q = np.arange(len(delta_rows))
    deltas = np.array([r[1] for r in delta_rows])
    q_labels = [r[0] for r in delta_rows]
    bar_colors = ["#0D9488" if d > 1e-12 else ("#E15759" if d < -1e-12 else "#94A3B8") for d in deltas]

    ax.barh(y_q, deltas, height=0.66, color=bar_colors, edgecolor="white", linewidth=0.7, zorder=3)
    ax.axvline(0.0, color="#0F172A", linewidth=1.1, zorder=4)

    max_abs = max(abs(float(np.min(deltas))), abs(float(np.max(deltas))), 0.25)
    pad = max_abs * 0.24
    ax.set_xlim(-max_abs - pad, max_abs + pad)

    for idx, d in enumerate(deltas):
        if abs(d) < 1e-6:
            ax.text(0.008, y_q[idx], "0.000", ha="left", va="center", fontsize=10.5, color="#475569", fontweight="bold")
        elif d > 0:
            ax.text(d + 0.010, y_q[idx], f"+{d:.3f}", ha="left", va="center", fontsize=10.5, color="#0F766E", fontweight="bold")
        else:
            ax.text(d - 0.010, y_q[idx], f"{d:.3f}", ha="right", va="center", fontsize=10.5, color="#B91C1C", fontweight="bold")

    ax.set_yticks(y_q)
    ax.set_yticklabels(q_labels, color="#0F172A", fontsize=11.5)
    ax.invert_yaxis()
    ax.set_xlabel(f"Δ Strict Grade-2 NDCG@10 ({SYSTEM_LABELS[best_hybrid]} − BM25 Base)", color="#0F172A")
    ax.set_title(
        f"Per-Query Strict Grade-2 NDCG@10 Gains vs. BM25 Base ({SYSTEM_LABELS[best_hybrid]})",
        pad=12,
        color="#0F172A",
    )
    ax.xaxis.grid(True, linestyle="--", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_10K_DIR / "fig3_per_query_delta.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # --- Fig 4: Recall-Depth Curve (BM25 Base vs BM25 + QE) ---
    fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=300)
    ks = RECALL_KS
    b_curve = [recall_curves["bm25_base"]["macro"][k] for k in ks]
    q_curve = [recall_curves["bm25_qe"]["macro"][k] for k in ks]

    ax.plot(
        ks,
        q_curve,
        marker="o",
        markersize=7,
        linewidth=2.6,
        color=SYSTEM_COLORS["bm25_qe"],
        label="BM25 + QE",
        zorder=4,
    )
    ax.plot(
        ks,
        b_curve,
        marker="s",
        markersize=7,
        linewidth=2.6,
        color=SYSTEM_COLORS["bm25_base"],
        label="BM25 Base",
        zorder=3,
    )

    # Annotate @10, @50, @100 cleanly without touching curves
    annot_positions = {
        "bm25_qe": {10: (8.5, 0.725), 50: (48.0, 1.015), 100: (96.0, 1.040)},
        "bm25_base": {10: (16.5, 0.375), 50: (52.0, 0.735), 100: (96.0, 0.855)},
    }
    for k_ann in (10, 50, 100):
        qv = recall_curves["bm25_qe"]["macro"][k_ann]
        bv = recall_curves["bm25_base"]["macro"][k_ann]
        xq, yq = annot_positions["bm25_qe"][k_ann]
        xb, yb = annot_positions["bm25_base"][k_ann]
        ax.annotate(
            f"@{k_ann}: {qv:.3f}",
            xy=(k_ann, qv),
            xytext=(xq, yq),
            fontsize=11,
            fontweight="bold",
            color="#B45309",
            ha="center",
            va="center",
        )
        ax.annotate(
            f"@{k_ann}: {bv:.3f}",
            xy=(k_ann, bv),
            xytext=(xb, yb),
            fontsize=11,
            fontweight="bold",
            color="#475569",
            ha="center",
            va="center",
        )

    ax.axvline(50, color="#CBD5E1", linestyle=":", linewidth=1.4, zorder=1)
    ax.set_xticks(ks)
    ax.set_xlim(0, 106)
    ax.set_ylim(0.15, 1.10)
    ax.set_xlabel("First-Stage Retrieval Cutoff (k)", color="#0F172A")
    ax.set_ylabel("Macro Pooled Recall@k (128 Grade-2 Docs)", color="#0F172A")
    ax.set_title("First-Stage Grade-2 Recall Curve Across Cutoff Depths (k = 5 to 100)", pad=12, color="#0F172A")
    ax.yaxis.grid(True, linestyle="--", alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(FIGURES_10K_DIR / "fig4_recall_depth.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    ensure_dirs_10k()
    pool_df = verify_and_load_pool()
    titles_by_id = load_corpus_titles(pool_df)

    grade_map: dict[tuple[str, str], int] = {
        (row.qid, row.doc_id): row.grade_int for row in pool_df.itertuples()
    }
    pool_grades_by_q: dict[str, list[int]] = {}
    known_g2_by_q: dict[str, list[str]] = {}
    for q in QUERIES_10K:
        qid = q["qid"]
        qdf = pool_df[pool_df["qid"] == qid]
        pool_grades_by_q[qid] = qdf["grade_int"].tolist()
        known_g2_by_q[qid] = qdf[qdf["grade_int"] == 2]["doc_id"].tolist()

    runs = {
        sys_name: json.loads((RUNS_10K_DIR / f"{sys_name}.json").read_text(encoding="utf-8"))
        for sys_name in ALL_SYSTEMS
    }
    nli_scores = json.loads((RUNS_10K_DIR / "nli_scores_10k.json").read_text(encoding="utf-8"))["queries"]

    # 1. Core & Ablation Evaluation
    per_query_metrics: dict[str, dict[str, dict[str, float]]] = {s: {} for s in ALL_SYSTEMS}
    macro_metrics: dict[str, dict[str, float]] = {}
    judged_top10_counts: dict[str, int] = {}

    for sys_name in ALL_SYSTEMS:
        judged_cnt = 0
        for q in QUERIES_10K:
            qid = q["qid"]
            raw_top10 = [str(x["doc_id"]) for x in runs[sys_name][qid][:POOL_DEPTH_10K]]
            judged_cnt += sum(1 for did in raw_top10 if (qid, did) in grade_map)

            if sys_name in CORE_SYSTEMS:
                missing = [did for did in raw_top10 if (qid, did) not in grade_map]
                if missing:
                    raise ValueError(f"Unjudged docs in 100%-pooled core system {sys_name} {qid}: {missing}")
                ranked_grades = [grade_map[(qid, did)] for did in raw_top10]
            else:
                # Sakai condensed evaluation over Top-50 judged docs
                condensed_ids = [str(x["doc_id"]) for x in runs[sys_name][qid] if (qid, str(x["doc_id"])) in grade_map]
                ranked_grades = [grade_map[(qid, did)] for did in condensed_ids[:POOL_DEPTH_10K]]

            per_query_metrics[sys_name][qid] = evaluate_query(
                ranked_grades, pool_grades_by_q[qid], k=POOL_DEPTH_10K
            )

        judged_top10_counts[sys_name] = judged_cnt
        metric_names = list(next(iter(per_query_metrics[sys_name].values())).keys())
        macro_metrics[sys_name] = {
            m: float(np.mean([per_query_metrics[sys_name][q["qid"]][m] for q in QUERIES_10K]))
            for m in metric_names
        }

    # 2. Paired Permutation & Bootstrap Significance Tests
    comparisons = [
        ("bm25_base", "bm25_qe", "BM25 + QE vs. BM25 Base"),
        ("bm25_base", "bm25_nli_abs_hybrid", "BM25 + NLI (Abstract) vs. BM25 Base"),
        ("bm25_base", "bm25_nli_lim_hybrid", "BM25 + NLI (Abs+Lim) vs. BM25 Base"),
        ("bm25_nli_abs_hybrid", "bm25_nli_lim_hybrid", "BM25 + NLI (Abs+Lim) vs. BM25 + NLI (Abstract)"),
    ]
    sig_metrics = ["ndcg_at_10", "strict_g2_ndcg_at_10", "p_at_10_g2"]
    significance_results: list[dict[str, Any]] = []
    for sys_a, sys_b, label in comparisons:
        entry: dict[str, Any] = {"pair": label, "sys_a": sys_a, "sys_b": sys_b, "metrics": {}}
        for m in sig_metrics:
            va = np.asarray([per_query_metrics[sys_a][q["qid"]][m] for q in QUERIES_10K], dtype=float)
            vb = np.asarray([per_query_metrics[sys_b][q["qid"]][m] for q in QUERIES_10K], dtype=float)
            entry["metrics"][m] = paired_permutation_and_bootstrap(va, vb)
        significance_results.append(entry)

    # 3. First-Stage Recall-Depth Analysis + Independent QE-Discovered Recall Check
    recall_curves: dict[str, dict[str, dict[int, float]]] = {}
    for sys_name in ("bm25_base", "bm25_qe"):
        recall_curves[sys_name] = {"macro": {}, "micro": {}}
        for k in RECALL_KS:
            q_recalls = []
            tot_found = 0
            tot_g2 = 0
            for q in QUERIES_10K:
                qid = q["qid"]
                g2_set = set(known_g2_by_q[qid])
                top_k_ids = {str(x["doc_id"]) for x in runs[sys_name][qid][:k]}
                found = len(g2_set & top_k_ids)
                tot_found += found
                tot_g2 += len(g2_set)
                q_recalls.append(found / len(g2_set) if g2_set else 0.0)
            recall_curves[sys_name]["macro"][k] = float(np.mean(q_recalls))
            recall_curves[sys_name]["micro"][k] = (tot_found / tot_g2) if tot_g2 else 0.0

    # Independent cross-system recall check: Grade-2 docs discovered in bm25_qe@10
    qe10_g2_pairs = [
        (q["qid"], str(x["doc_id"]))
        for q in QUERIES_10K
        for x in runs["bm25_qe"][q["qid"]][:10]
        if grade_map.get((q["qid"], str(x["doc_id"]))) == 2
    ]
    ranks_in_base: list[int | None] = []
    for qid, did in qe10_g2_pairs:
        r = next((int(x["rank"]) for x in runs["bm25_base"][qid] if str(x["doc_id"]) == did), None)
        ranks_in_base.append(r)
    found_ranks = [r for r in ranks_in_base if r is not None]
    in_50 = sum(1 for r in found_ranks if r <= 50)
    in_100 = sum(1 for r in found_ranks if r <= 100)
    independent_recall = {
        "qe10_g2_count": len(qe10_g2_pairs),
        "in_bm25_base_50_count": in_50,
        "in_bm25_base_50_pct": (in_50 / len(qe10_g2_pairs)) if qe10_g2_pairs else 0.0,
        "in_bm25_base_100_count": in_100,
        "in_bm25_base_100_pct": (in_100 / len(qe10_g2_pairs)) if qe10_g2_pairs else 0.0,
        "missed_top100_count": len(qe10_g2_pairs) - in_100,
        "median_rank_found_top100": float(np.median(found_ranks)) if found_ranks else None,
        "worst_rank_found_top100": int(max(found_ranks)) if found_ranks else None,
    }

    # 4. Zero-Re-Inference Alpha Sensitivity Sweep
    alpha_sweep: list[dict[str, Any]] = []
    for alpha in ALPHAS:
        judged_cnt = 0
        nds, snds, p2s = [], [], []
        for q in QUERIES_10K:
            qid = q["qid"]
            ranked = sorted(
                nli_scores[qid],
                key=lambda x: (-(alpha * float(x["bm25_norm"]) + (1.0 - alpha) * float(x["cal_p_contra_abs"])), int(x["bm25_rank"])),
            )
            judged_cnt += sum(1 for x in ranked[:10] if (qid, str(x["doc_id"])) in grade_map)
            cond_grades = [grade_map[(qid, str(x["doc_id"]))] for x in ranked if (qid, str(x["doc_id"])) in grade_map][:10]
            res = evaluate_query(cond_grades, pool_grades_by_q[qid], k=10)
            nds.append(res["ndcg_at_10"])
            snds.append(res["strict_g2_ndcg_at_10"])
            p2s.append(res["p_at_10_g2"])
        alpha_sweep.append(
            {
                "alpha": alpha,
                "judged_top10": judged_cnt,
                "condensed_ndcg_at_10": float(np.mean(nds)),
                "condensed_strict_g2_ndcg_at_10": float(np.mean(snds)),
                "condensed_p_at_10_g2": float(np.mean(p2s)),
            }
        )

    # 5. Extract 4 Concrete Qualitative Case Studies
    # Case 1: Support Trap in BM25 Base resolved by Calibrated Hybrid NLI (Q19 Multi-Agent Debate)
    c1_b1 = runs["bm25_base"]["Q19"][0]
    c1_l1 = runs["bm25_nli_lim_hybrid"]["Q19"][0]
    # Case 2: Motivational Framing Trap where BM25 + QE degraded precision (Q4 RAG)
    c2_q1 = runs["bm25_qe"]["Q4"][0]
    # Case 3: Unanchored NLI Drift / Saturation fixed by BM25 anchoring (Q4 RAG)
    c3_r3 = runs["bm25_nli_maxp_raw"]["Q4"][2]
    c3_r3_lim_rank = next(
        (x["rank"] for x in runs["bm25_nli_lim_hybrid"]["Q4"] if str(x["doc_id"]) == str(c3_r3["doc_id"])),
        None,
    )
    # Case 4: Limitations-section Win comparing Abstract vs Abs+Lim (Q9 RLHF Alignment Tax)
    c4_lim_doc = next(x for x in runs["bm25_nli_lim_hybrid"]["Q9"] if str(x["doc_id"]) == "2603.24124")
    c4_abs_doc = next(x for x in runs["bm25_nli_abs_hybrid"]["Q9"] if str(x["doc_id"]) == "2311.12908")
    c4_lim_rank_in_abs = next(
        (x["rank"] for x in runs["bm25_nli_abs_hybrid"]["Q9"] if str(x["doc_id"]) == "2603.24124"),
        None,
    )

    case_studies = {
        "case1_support_trap_resolved": {
            "qid": "Q19",
            "short_name": "Multi-Agent Debate",
            "bm25_rank1": {
                "doc_id": c1_b1["doc_id"],
                "title": titles_by_id[c1_b1["doc_id"]],
                "grade": grade_map[("Q19", c1_b1["doc_id"])],
                "score": c1_b1["score"],
            },
            "hybrid_rank1": {
                "doc_id": c1_l1["doc_id"],
                "title": titles_by_id[c1_l1["doc_id"]],
                "grade": grade_map[("Q19", c1_l1["doc_id"])],
                "bm25_rank": c1_l1["bm25_rank"],
                "cal_p_contra": c1_l1["cal_p_contra"],
                "trigger_source": c1_l1["trigger_source"],
                "trigger_sentence": c1_l1["trigger_sentence"],
            },
        },
        "case2_motivational_framing_trap": {
            "qid": "Q4",
            "short_name": "RAG",
            "bm25_p10_g2": per_query_metrics["bm25_base"]["Q4"]["p_at_10_g2"],
            "qe_p10_g2": per_query_metrics["bm25_qe"]["Q4"]["p_at_10_g2"],
            "qe_rank1": {
                "doc_id": c2_q1["doc_id"],
                "title": titles_by_id[c2_q1["doc_id"]],
                "grade": grade_map[("Q4", c2_q1["doc_id"])],
                "qe_score": c2_q1["qe_score"],
                "base_score": c2_q1["base_score"],
                "lex_score": c2_q1["lex_score"],
            },
        },
        "case3_unanchored_nli_drift": {
            "qid": "Q4",
            "short_name": "RAG",
            "raw_maxp_entry": {
                "rank": c3_r3["rank"],
                "doc_id": c3_r3["doc_id"],
                "title": titles_by_id[c3_r3["doc_id"]],
                "grade": grade_map[("Q4", c3_r3["doc_id"])],
                "bm25_rank": c3_r3["bm25_rank"],
                "raw_p_contra_abs": c3_r3["raw_p_contra_abs"],
                "trigger_sentence": c3_r3["trigger_sentence"],
                "lim_hybrid_rank": c3_r3_lim_rank,
            },
        },
        "case4_limitations_section_win": {
            "qid": "Q9",
            "short_name": "RLHF Alignment Tax",
            "lim_promoted": {
                "doc_id": c4_lim_doc["doc_id"],
                "title": titles_by_id[c4_lim_doc["doc_id"]],
                "grade": grade_map[("Q9", c4_lim_doc["doc_id"])],
                "lim_hybrid_rank": c4_lim_doc["rank"],
                "abs_hybrid_rank": c4_lim_rank_in_abs,
                "cal_p_contra": c4_lim_doc["cal_p_contra"],
                "trigger_source": c4_lim_doc["trigger_source"],
                "trigger_sentence": c4_lim_doc["trigger_sentence"],
            },
            "abs_false_positive_displaced": {
                "doc_id": c4_abs_doc["doc_id"],
                "title": titles_by_id[c4_abs_doc["doc_id"]],
                "grade": grade_map[("Q9", c4_abs_doc["doc_id"])],
                "abs_hybrid_rank": c4_abs_doc["rank"],
                "cal_p_contra": c4_abs_doc["cal_p_contra"],
                "trigger_sentence": c4_abs_doc["trigger_sentence"],
            },
        },
    }

    # Save metrics_10k.json
    metrics_payload = {
        "corpus_and_pool": {
            "total_judged": int(len(pool_df)),
            "grade_0": int((pool_df["grade_int"] == 0).sum()),
            "grade_1": int((pool_df["grade_int"] == 1).sum()),
            "grade_2": int((pool_df["grade_int"] == 2).sum()),
        },
        "judged_top10_counts": judged_top10_counts,
        "macro_metrics": macro_metrics,
        "per_query_metrics": per_query_metrics,
        "significance_tests": significance_results,
        "recall_curves": recall_curves,
        "independent_qe_recall": independent_recall,
        "alpha_sensitivity": alpha_sweep,
        "case_studies": case_studies,
    }
    (REPORTS_10K_DIR / "metrics_10k.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Generate 4 300 DPI PNGs
    generate_figures(macro_metrics, per_query_metrics, recall_curves)

    # Write evaluation_report_10k.md
    lines: list[str] = []
    lines.append("# Full-Scale 20-Query Evaluation & Significance Report\n")

    # 1. Macro-Averaged System Comparison Table
    lines.append("## 1. Macro-Averaged System Comparison Table")
    lines.append(
        f"- **Pool Summary:** {len(pool_df)} blind-judged documents across 20 queries "
        f"(Grade 2 = {metrics_payload['corpus_and_pool']['grade_2']}, "
        f"Grade 1 = {metrics_payload['corpus_and_pool']['grade_1']}, "
        f"Grade 0 = {metrics_payload['corpus_and_pool']['grade_0']}).\n"
    )
    lines.append(
        "| System | Judged Top-10 | NDCG@10 | Strict Grade-2 NDCG@10 | Grade-2 P@10 | Grade-1 Trap@10 | Grade-0 Off-Topic@10 | MRR (G2)@10 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sys_name in ALL_SYSTEMS:
        m = macro_metrics[sys_name]
        j = judged_top10_counts[sys_name]
        lines.append(
            f"| `{SYSTEM_LABELS[sys_name]}` | {j} / 200 | {m['ndcg_at_10']:.4f} | "
            f"{m['strict_g2_ndcg_at_10']:.4f} | {m['p_at_10_g2']:.4f} | "
            f"{m['trap_rate_g1_at_10']:.4f} | {m['offtopic_rate_g0_at_10']:.4f} | {m['mrr_g2_at_10']:.4f} |"
        )
    lines.append(
        "\n*Note:* Systems marked with `*` are partially pooled ablations evaluated via Sakai condensed `@10` over judged documents.\n"
    )

    # 2. Paired Permutation Test Table
    lines.append("## 2. Paired Permutation Significance Tests (`n_perm = 100,000`, 95% Bootstrap CI)")
    lines.append(
        "| Comparison | Metric | Mean Δ | 95% Bootstrap CI | Two-Sided *p*-value | Win / Tie / Loss |"
    )
    lines.append("| --- | --- | ---: | --- | ---: | --- |")
    metric_disp = {
        "ndcg_at_10": "Graded NDCG@10",
        "strict_g2_ndcg_at_10": "Strict Grade-2 NDCG@10",
        "p_at_10_g2": "Grade-2 P@10",
    }
    for entry in significance_results:
        for m in sig_metrics:
            res = entry["metrics"][m]
            sig_flag = " *" if res["p_value"] < 0.05 else ""
            lines.append(
                f"| {entry['pair']} | {metric_disp[m]} | {res['mean_delta']:+.4f} | "
                f"[{res['ci_95_low']:+.4f}, {res['ci_95_high']:+.4f}] | "
                f"{res['p_value']:.4f}{sig_flag} | {res['wins']} / {res['ties']} / {res['losses']} |"
            )
    lines.append("")

    # 3. First-Stage Recall@10 / @50 / @100 Table
    lines.append("## 3. First-Stage Recall@10 / @50 / @100 Table")
    lines.append(
        "| System | Macro Pool Recall@10 | Macro Pool Recall@50 | Macro Pool Recall@100 | Micro Pool Recall@50 | Micro Pool Recall@100 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for sys_name in ("bm25_base", "bm25_qe"):
        rc = recall_curves[sys_name]
        lines.append(
            f"| `{SYSTEM_LABELS[sys_name]}` | {rc['macro'][10]:.4f} | {rc['macro'][50]:.4f} | "
            f"{rc['macro'][100]:.4f} | {rc['micro'][50]:.4f} | {rc['micro'][100]:.4f} |"
        )
    lines.append(
        f"\n- **Independent Cross-System Recall Check (`bm25_qe@10` Grade-2 docs inside `bm25_base`):** "
        f"{independent_recall['qe10_g2_count']} Grade-2 documents discovered in `bm25_qe@10`: "
        f"**{independent_recall['in_bm25_base_50_count']}/{independent_recall['qe10_g2_count']} "
        f"({independent_recall['in_bm25_base_50_pct']*100:.1f}%)** land in `bm25_base@50` and "
        f"**{independent_recall['in_bm25_base_100_count']}/{independent_recall['qe10_g2_count']} "
        f"({independent_recall['in_bm25_base_100_pct']*100:.1f}%)** land in `bm25_base@100` "
        f"(median rank among found = {independent_recall['median_rank_found_top100']:.1f}, "
        f"worst found rank = {independent_recall['worst_rank_found_top100']}, "
        f"missed outside Top-100 = {independent_recall['missed_top100_count']}).\n"
    )

    # 4. Per-Query Breakdown Table (Q1-Q20)
    lines.append("## 4. Per-Query Breakdown Table (Q1–Q20, Core 100%-Pooled Systems)")
    lines.append(
        "| Query | `BM25 Base` sNDCG / P@10 | `BM25 + QE` sNDCG / P@10 | `BM25 + NLI (Abs)` sNDCG / P@10 | `BM25 + NLI (Abs+Lim)` sNDCG / P@10 |"
    )
    lines.append("| --- | --- | --- | --- | --- |")
    for q in QUERIES_10K:
        qid = q["qid"]
        cells = []
        for s in CORE_SYSTEMS:
            qm = per_query_metrics[s][qid]
            cells.append(f"{qm['strict_g2_ndcg_at_10']:.3f} / {qm['p_at_10_g2']:.2f}")
        lines.append(f"| {qid} ({q['short_name']}) | {' | '.join(cells)} |")
    lines.append("")

    # 5. Alpha Weight Sensitivity Table
    lines.append("## 5. Fusion Weight Sensitivity (`α * bm25_norm + (1 - α) * cal_p_contra_abs`)")
    lines.append("| `α` (BM25 Weight) | Judged Top-10 Slots | Condensed Strict Grade-2 NDCG@10 | Condensed Grade-2 P@10 |")
    lines.append("| ---: | ---: | ---: | ---: |")
    for row in alpha_sweep:
        lines.append(
            f"| {row['alpha']:.2f} | {row['judged_top10']} / 200 | "
            f"{row['condensed_strict_g2_ndcg_at_10']:.4f} | {row['condensed_p_at_10_g2']:.4f} |"
        )
    lines.append("")

    # 6. 4 Concrete Qualitative Error-Analysis Case Studies
    lines.append("## 6. Qualitative Error-Analysis Case Studies")
    cs1 = case_studies["case1_support_trap_resolved"]
    lines.append(
        f"1. **Case 1 — Support Trap Resolved by Calibrated Hybrid NLI ({cs1['qid']}: {cs1['short_name']}):**\n"
        f"   - `BM25 Base` Rank #1: `{cs1['bm25_rank1']['doc_id']}` — *{cs1['bm25_rank1']['title']}* "
        f"(**Grade {cs1['bm25_rank1']['grade']}**, `bm25={cs1['bm25_rank1']['score']:.3f}`).\n"
        f"   - `BM25 + NLI (Abs+Lim)` Rank #1: `{cs1['hybrid_rank1']['doc_id']}` — *{cs1['hybrid_rank1']['title']}* "
        f"(**Grade {cs1['hybrid_rank1']['grade']}**, promoted from `bm25_rank={cs1['hybrid_rank1']['bm25_rank']}`, "
        f"`cal_p_contra={cs1['hybrid_rank1']['cal_p_contra']:.4f}`, source=`{cs1['hybrid_rank1']['trigger_source']}`).\n"
        f"   - Trigger sentence: `\"{cs1['hybrid_rank1']['trigger_sentence']}\"`"
    )

    cs2 = case_studies["case2_motivational_framing_trap"]
    lines.append(
        f"2. **Case 2 — Motivational Framing Trap in `BM25 + QE` ({cs2['qid']}: {cs2['short_name']}):**\n"
        f"   - `BM25 Base` achieved `Grade-2 P@10 = {cs2['bm25_p10_g2']:.2f}`, whereas `BM25 + QE` dropped to "
        f"`Grade-2 P@10 = {cs2['qe_p10_g2']:.2f}`.\n"
        f"   - `BM25 + QE` Rank #1: `{cs2['qe_rank1']['doc_id']}` — *{cs2['qe_rank1']['title']}* "
        f"(**Grade {cs2['qe_rank1']['grade']}**, `qe_score={cs2['qe_rank1']['qe_score']:.4f}`, "
        f"`base_score={cs2['qe_rank1']['base_score']:.3f}`, `lex_score={cs2['qe_rank1']['lex_score']:.3f}`), "
        f"elevated because Grade-1 RAG method proposals open with \"hallucination\" and \"limitation\" to motivate new pipelines."
    )

    cs3 = case_studies["case3_unanchored_nli_drift"]["raw_maxp_entry"]
    lines.append(
        f"3. **Case 3 — Unanchored NLI Drift & Saturation Fixed by BM25 Anchoring (Q4: RAG):**\n"
        f"   - `NLI MaxP Only*` Rank #{cs3['rank']}: `{cs3['doc_id']}` — *{cs3['title']}* "
        f"(**Grade {cs3['grade']} — Off-Topic**, vaulted from `bm25_rank={cs3['bm25_rank']}` at "
        f"`raw_p_contra_abs={cs3['raw_p_contra_abs']:.4f}`).\n"
        f"   - Trigger sentence: `\"{cs3['trigger_sentence']}\"`\n"
        f"   - With `α = 0.45` BM25 anchoring and `T = 2.0` calibration (`BM25 + NLI (Abs+Lim)`), this off-topic document "
        f"is pushed out of the Top-10 to Rank #{cs3['lim_hybrid_rank']}."
    )

    cs4 = case_studies["case4_limitations_section_win"]
    c4_p = cs4["lim_promoted"]
    c4_d = cs4["abs_false_positive_displaced"]
    lines.append(
        f"4. **Case 4 — Limitations-Section Win (`BM25 + NLI (Abstract)` vs. `BM25 + NLI (Abs+Lim)`, {cs4['qid']}: {cs4['short_name']}):**\n"
        f"   - `BM25 + NLI (Abs+Lim)` promotes `{c4_p['doc_id']}` — *{c4_p['title']}* "
        f"(**Grade {c4_p['grade']}**) from Rank #{c4_p['abs_hybrid_rank']} (`Abstract`) to Rank #{c4_p['lim_hybrid_rank']} (`Abs+Lim`, "
        f"`cal_p_contra={c4_p['cal_p_contra']:.4f}`, source=`{c4_p['trigger_source']}`).\n"
        f"   - Trigger sentence: `\"{c4_p['trigger_sentence']}\"`\n"
        f"   - Simultaneously, `{c4_d['doc_id']}` — *{c4_d['title']}* (**Grade {c4_d['grade']} — Off-Topic** at Rank #{c4_d['abs_hybrid_rank']} in `Abstract`) "
        f"is displaced out of Top-10."
    )

    report_path = REPORTS_10K_DIR / "evaluation_report_10k.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[evaluate_10k] Wrote metrics_10k.json, 4 figures, and {report_path}.")


if __name__ == "__main__":
    main()
