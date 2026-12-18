# Counter-Evidence Retrieval for Machine Learning Research Claims

**Aadit Engineer** — CS 6200: Information Retrieval, Khoury College of Computer Sciences, Northeastern University

## Overview & Motivation

Standard academic search engines suffer from a severe **Support Trap** when evaluating ML/NLP research claims: across 20 core claims over 10,441 arXiv papers, **69.0%** of `BM25 Base` Top-10 results are routine supporting or extension papers (Grade 1), while only **27.5%** expose genuine limitations, failure modes, or boundary conditions (Grade 2). This project investigates drift-safe contrastive query expansion, HTML5 Limitations/Discussion section extraction, and temperature-calibrated sentence-level MaxP NLI re-ranking (`cross-encoder/nli-deberta-v3-small`) to surface high-precision counter-evidence.

- **Final Paper:** [`report/final_report.pdf`](report/final_report.pdf)
- **Blind-Graded Relevance Pool (390 documents, 0/1/2 rubric):** [`data_10k/blind_pool_10k.csv`](data_10k/blind_pool_10k.csv)
- **Full Evaluation Report:** [`reports_10k/evaluation_report_10k.md`](reports_10k/evaluation_report_10k.md)

## Key Results (Depth-10 Macro Averages, 20 Queries, N = 10,441)

| System | Judged Top-10 | NDCG@10 | Strict G2 NDCG@10 | Grade-2 P@10 | Grade-1 Trap@10 | Grade-0 Off-Topic@10 | MRR (G2)@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BM25 Base` | 200 / 200 | 0.6104 | 0.3551 | 0.2750 | 0.6900 | 0.0350 | 0.4896 |
| `BM25 + QE` | 200 / 200 | 0.7082 | 0.5404 | 0.4000 | 0.5450 | 0.0550 | 0.6829 |
| `BM25 + NLI (Abstract)` | 200 / 200 | 0.6503 | 0.4264 | 0.3100 | 0.6350 | 0.0550 | 0.5951 |
| `BM25 + NLI (Abs+Lim)` | 200 / 200 | 0.6623 | 0.4363 | 0.3200 | 0.6450 | 0.0350 | 0.5954 |
| `NLI MaxP Only*` | 123 / 200 | 0.6620 | 0.4587 | 0.3400 | 0.6000 | 0.0600 | 0.6054 |
| `Uncalibrated Hybrid*` | 197 / 200 | 0.6442 | 0.4123 | 0.3050 | 0.6500 | 0.0450 | 0.5592 |

*\*Partially pooled ablation diagnostics evaluated via Sakai condensed `@10` over judged documents.*

- **Statistical Significance (two-sided paired permutation tests, 100,000 permutations):**
  - `BM25 + QE` vs. `BM25 Base`: **+52.2%** Strict Grade-2 NDCG@10 (`p = 0.0052`, 14 wins / 6 losses).
  - `BM25 + NLI (Abs+Lim)` vs. `BM25 Base`: **+22.9%** Strict Grade-2 NDCG@10 (`p = 0.0210`, 11 wins / 4 ties / 5 losses).
- **First-Stage Recall@50 Diagnostic:** `BM25 Base` achieves **80.4%** macro pooled Recall@50 (`92.4%` @100; `72.5%` @50 on independent QE-discovered Grade-2 docs), whereas `BM25 + QE` reaches **96.9%** Recall@50 (`100.0%` @100).

## Visualizations

![Counter-Evidence Retrieval Performance @ 10](reports_10k/figures/fig1_system_comparison.png)

![First-Stage Grade-2 Recall Curve](reports_10k/figures/fig4_recall_depth.png)

## Repository Structure

```text
.
├── src/
│   ├── config_10k.py           # 20-query contract, paths, lexicons, tokenizer
│   ├── fetch_corpus_10k.py     # Resumable arXiv API collector & deduplicator
│   ├── run_stage1_10k.py       # BM25 & multiplicative-gated BM25+QE (Top-100)
│   ├── fetch_limitations.py    # HTML5 Limitations/Discussion extractor (arXiv/ar5iv)
│   ├── run_stage2_10k.py       # Calibrated sentence-level MaxP NLI re-ranker
│   ├── build_pool_10k.py       # Depth-10 blind pool builder
│   └── evaluate_10k.py         # Metrics, permutation tests, recall analysis, figures
├── data_10k/
│   ├── blind_pool_10k.csv      # 390 blind-judged documents (0/1/2 + notes)
│   ├── fetch_meta_10k.json     # Corpus collection summary statistics
│   └── limitations_cache.jsonl # Extracted Limitations/Discussion sections
├── runs_10k/                   # Ranked JSON outputs & raw NLI diagnostic scores
├── reports_10k/
│   ├── evaluation_report_10k.md
│   ├── metrics_10k.json
│   └── figures/                # 4 publication-grade 300 DPI PNG charts
├── report/
│   └── final_report.pdf        # Final compiled research report
├── requirements.txt
└── .gitignore
```

## Reproducibility

### Instant Evaluation Reproduction
Using the committed ranked runs (`runs_10k/`) and blind judgments (`data_10k/blind_pool_10k.csv`):

```bash
pip install -r requirements.txt
python src/evaluate_10k.py
```

### Full End-to-End Rebuild from arXiv
```bash
python src/fetch_corpus_10k.py
python src/run_stage1_10k.py
python src/fetch_limitations.py
python src/run_stage2_10k.py
python src/evaluate_10k.py
```
