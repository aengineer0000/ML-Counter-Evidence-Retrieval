# Full-Scale 20-Query Evaluation & Significance Report

## 1. Macro-Averaged System Comparison Table
- **Pool Summary:** 390 blind-judged documents across 20 queries (Grade 2 = 128, Grade 1 = 241, Grade 0 = 21).

| System | Judged Top-10 | NDCG@10 | Strict Grade-2 NDCG@10 | Grade-2 P@10 | Grade-1 Trap@10 | Grade-0 Off-Topic@10 | MRR (G2)@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BM25 Base` | 200 / 200 | 0.6104 | 0.3551 | 0.2750 | 0.6900 | 0.0350 | 0.4896 |
| `BM25 + QE` | 200 / 200 | 0.7082 | 0.5404 | 0.4000 | 0.5450 | 0.0550 | 0.6829 |
| `BM25 + NLI (Abstract)` | 200 / 200 | 0.6503 | 0.4264 | 0.3100 | 0.6350 | 0.0550 | 0.5951 |
| `BM25 + NLI (Abs+Lim)` | 200 / 200 | 0.6623 | 0.4363 | 0.3200 | 0.6450 | 0.0350 | 0.5954 |
| `NLI MaxP Only*` | 123 / 200 | 0.6620 | 0.4587 | 0.3400 | 0.6000 | 0.0600 | 0.6054 |
| `Uncalibrated Hybrid*` | 197 / 200 | 0.6442 | 0.4123 | 0.3050 | 0.6500 | 0.0450 | 0.5592 |

*Note:* Systems marked with `*` are partially pooled ablations evaluated via Sakai condensed `@10` over judged documents.

## 2. Paired Permutation Significance Tests (`n_perm = 100,000`, 95% Bootstrap CI)
| Comparison | Metric | Mean Δ | 95% Bootstrap CI | Two-Sided *p*-value | Win / Tie / Loss |
| --- | --- | ---: | --- | ---: | --- |
| BM25 + QE vs. BM25 Base | Graded NDCG@10 | +0.0979 | [+0.0319, +0.1612] | 0.0103 * | 13 / 0 / 7 |
| BM25 + QE vs. BM25 Base | Strict Grade-2 NDCG@10 | +0.1852 | [+0.0728, +0.2931] | 0.0052 * | 14 / 0 / 6 |
| BM25 + QE vs. BM25 Base | Grade-2 P@10 | +0.1250 | [+0.0500, +0.2000] | 0.0080 * | 15 / 2 / 3 |
| BM25 + NLI (Abstract) vs. BM25 Base | Graded NDCG@10 | +0.0399 | [-0.0035, +0.0916] | 0.1229 | 8 / 3 / 9 |
| BM25 + NLI (Abstract) vs. BM25 Base | Strict Grade-2 NDCG@10 | +0.0713 | [+0.0082, +0.1424] | 0.0515 | 8 / 3 / 9 |
| BM25 + NLI (Abstract) vs. BM25 Base | Grade-2 P@10 | +0.0350 | [-0.0100, +0.0850] | 0.2600 | 6 / 10 / 4 |
| BM25 + NLI (Abs+Lim) vs. BM25 Base | Graded NDCG@10 | +0.0520 | [+0.0115, +0.1026] | 0.0234 * | 11 / 4 / 5 |
| BM25 + NLI (Abs+Lim) vs. BM25 Base | Strict Grade-2 NDCG@10 | +0.0811 | [+0.0197, +0.1571] | 0.0210 * | 11 / 4 / 5 |
| BM25 + NLI (Abs+Lim) vs. BM25 Base | Grade-2 P@10 | +0.0450 | [-0.0000, +0.1000] | 0.1566 | 7 / 10 / 3 |
| BM25 + NLI (Abs+Lim) vs. BM25 + NLI (Abstract) | Graded NDCG@10 | +0.0121 | [-0.0040, +0.0288] | 0.1781 | 10 / 5 / 5 |
| BM25 + NLI (Abs+Lim) vs. BM25 + NLI (Abstract) | Strict Grade-2 NDCG@10 | +0.0099 | [-0.0152, +0.0349] | 0.4582 | 9 / 5 / 6 |
| BM25 + NLI (Abs+Lim) vs. BM25 + NLI (Abstract) | Grade-2 P@10 | +0.0100 | [-0.0150, +0.0350] | 0.6871 | 4 / 14 / 2 |

## 3. First-Stage Recall@10 / @50 / @100 Table
| System | Macro Pool Recall@10 | Macro Pool Recall@50 | Macro Pool Recall@100 | Micro Pool Recall@50 | Micro Pool Recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BM25 Base` | 0.4198 | 0.8037 | 0.9235 | 0.8281 | 0.9375 |
| `BM25 + QE` | 0.6452 | 0.9686 | 1.0000 | 0.9609 | 1.0000 |

- **Independent Cross-System Recall Check (`bm25_qe@10` Grade-2 docs inside `bm25_base`):** 80 Grade-2 documents discovered in `bm25_qe@10`: **58/80 (72.5%)** land in `bm25_base@50` and **72/80 (90.0%)** land in `bm25_base@100` (median rank among found = 14.5, worst found rank = 96, missed outside Top-100 = 8).

## 4. Per-Query Breakdown Table (Q1–Q20, Core 100%-Pooled Systems)
| Query | `BM25 Base` sNDCG / P@10 | `BM25 + QE` sNDCG / P@10 | `BM25 + NLI (Abs)` sNDCG / P@10 | `BM25 + NLI (Abs+Lim)` sNDCG / P@10 |
| --- | --- | --- | --- | --- |
| Q1 (CoT) | 0.659 / 0.60 | 0.600 / 0.70 | 0.642 / 0.50 | 0.727 / 0.60 |
| Q2 (DPO vs PPO) | 0.228 / 0.20 | 0.554 / 0.30 | 0.219 / 0.20 | 0.228 / 0.20 |
| Q3 (LoRA) | 0.548 / 0.30 | 0.491 / 0.30 | 0.452 / 0.20 | 0.452 / 0.20 |
| Q4 (RAG) | 0.482 / 0.40 | 0.107 / 0.10 | 0.447 / 0.30 | 0.539 / 0.40 |
| Q5 (Attention Faithfulness) | 0.269 / 0.20 | 0.195 / 0.10 | 0.262 / 0.20 | 0.375 / 0.30 |
| Q6 (Scaling Laws) | 0.317 / 0.30 | 0.467 / 0.40 | 0.459 / 0.30 | 0.382 / 0.30 |
| Q7 (Synthetic Data) | 0.211 / 0.20 | 0.677 / 0.50 | 0.727 / 0.50 | 0.822 / 0.60 |
| Q8 (Cosine Similarity) | 0.390 / 0.30 | 0.704 / 0.40 | 0.384 / 0.30 | 0.375 / 0.30 |
| Q9 (RLHF Alignment Tax) | 0.503 / 0.30 | 0.573 / 0.40 | 0.421 / 0.40 | 0.439 / 0.40 |
| Q10 (MoE) | 0.000 / 0.00 | 0.526 / 0.40 | 0.000 / 0.00 | 0.000 / 0.00 |
| Q11 (Long-Context LLMs) | 0.148 / 0.10 | 0.746 / 0.30 | 0.148 / 0.10 | 0.148 / 0.10 |
| Q12 (LLM-as-a-Judge) | 0.606 / 0.70 | 0.568 / 0.60 | 0.703 / 0.70 | 0.709 / 0.70 |
| Q13 (Post-Training Quantization) | 0.495 / 0.30 | 0.610 / 0.40 | 0.725 / 0.50 | 0.673 / 0.50 |
| Q14 (In-Context Learning) | 0.098 / 0.10 | 0.535 / 0.40 | 0.289 / 0.30 | 0.186 / 0.20 |
| Q15 (Test-Time Compute Scaling) | 0.257 / 0.20 | 0.442 / 0.40 | 0.493 / 0.40 | 0.485 / 0.40 |
| Q16 (Speculative Decoding) | 0.508 / 0.20 | 0.464 / 0.30 | 0.390 / 0.10 | 0.390 / 0.10 |
| Q17 (Intrinsic Self-Correction) | 0.370 / 0.40 | 0.385 / 0.40 | 0.641 / 0.50 | 0.685 / 0.50 |
| Q18 (LLM Machine Unlearning) | 0.220 / 0.20 | 0.733 / 0.60 | 0.162 / 0.20 | 0.217 / 0.20 |
| Q19 (Multi-Agent Debate) | 0.402 / 0.40 | 0.663 / 0.60 | 0.572 / 0.40 | 0.501 / 0.30 |
| Q20 (Knowledge Distillation) | 0.390 / 0.10 | 0.765 / 0.40 | 0.390 / 0.10 | 0.390 / 0.10 |

## 5. Fusion Weight Sensitivity (`α * bm25_norm + (1 - α) * cal_p_contra_abs`)
| `α` (BM25 Weight) | Judged Top-10 Slots | Condensed Strict Grade-2 NDCG@10 | Condensed Grade-2 P@10 |
| ---: | ---: | ---: | ---: |
| 0.00 | 120 / 200 | 0.4454 | 0.3300 |
| 0.20 | 167 / 200 | 0.4541 | 0.3300 |
| 0.30 | 181 / 200 | 0.4447 | 0.3200 |
| 0.45 | 200 / 200 | 0.4264 | 0.3100 |
| 0.60 | 199 / 200 | 0.4204 | 0.3100 |
| 0.80 | 196 / 200 | 0.4181 | 0.3150 |
| 1.00 | 200 / 200 | 0.3551 | 0.2750 |

## 6. Qualitative Error-Analysis Case Studies
1. **Case 1 — Support Trap Resolved by Calibrated Hybrid NLI (Q19: Multi-Agent Debate):**
   - `BM25 Base` Rank #1: `2409.14051` — *GroupDebate: Enhancing the Efficiency of Multi-Agent Debate Using Group Discussion* (**Grade 1**, `bm25=34.831`).
   - `BM25 + NLI (Abs+Lim)` Rank #1: `2311.17371` — *Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs* (**Grade 2**, promoted from `bm25_rank=4`, `cal_p_contra=0.9362`, source=`abstract`).
   - Trigger sentence: `"Importantly, we find that multi-agent debating systems, in their current form, do not reliably outperform other proposed prompting strategies, such as self-consistency and ensembling using multiple reasoning paths."`
2. **Case 2 — Motivational Framing Trap in `BM25 + QE` (Q4: RAG):**
   - `BM25 Base` achieved `Grade-2 P@10 = 0.40`, whereas `BM25 + QE` dropped to `Grade-2 P@10 = 0.10`.
   - `BM25 + QE` Rank #1: `2505.18581` — *Removal of Hallucination on Hallucination: Debate-Augmented RAG* (**Grade 1**, `qe_score=1.2471`, `base_score=34.165`, `lex_score=11.369`), elevated because Grade-1 RAG method proposals open with "hallucination" and "limitation" to motivate new pipelines.
3. **Case 3 — Unanchored NLI Drift & Saturation Fixed by BM25 Anchoring (Q4: RAG):**
   - `NLI MaxP Only*` Rank #3: `2610.02926` — *Output Language Confusion under Multilingual Prompt Contamination* (**Grade 0 — Off-Topic**, vaulted from `bm25_rank=23` at `raw_p_contra_abs=0.9980`).
   - Trigger sentence: `"Output Language Confusion under Multilingual Prompt Contamination"`
   - With `α = 0.45` BM25 anchoring and `T = 2.0` calibration (`BM25 + NLI (Abs+Lim)`), this off-topic document is pushed out of the Top-10 to Rank #11.
4. **Case 4 — Limitations-Section Win (`BM25 + NLI (Abstract)` vs. `BM25 + NLI (Abs+Lim)`, Q9: RLHF Alignment Tax):**
   - `BM25 + NLI (Abs+Lim)` promotes `2603.24124` — *The Alignment Tax: Response Homogenization in Aligned LLMs and Its Implications for Uncertainty Estimation* (**Grade 2**) from Rank #29 (`Abstract`) to Rank #5 (`Abs+Lim`, `cal_p_contra=0.7813`, source=`limitations`).
   - Trigger sentence: `"SINdex achieves AUROC=0.451, below SE-Embedding (0.509); the coherence weighting provides no benefit when cos ¯ ​ ( C i ) ≈ 1 \overline{\cos}(C_{i})\approx 1 under homogenization."`
   - Simultaneously, `2311.12908` — *Diffusion Model Alignment Using Direct Preference Optimization* (**Grade 0 — Off-Topic** at Rank #9 in `Abstract`) is displaced out of Top-10.
