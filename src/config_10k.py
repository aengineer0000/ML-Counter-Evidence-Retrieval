"""Configuration, 20-query contract, paths, and tokenization utilities for the full-scale study."""

from pathlib import Path
import re

# Project directories
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_10K_DIR = ROOT_DIR / "data_10k"
RAW_BY_QUERY_DIR = DATA_10K_DIR / "raw_by_query"
RUNS_10K_DIR = ROOT_DIR / "runs_10k"
REPORTS_10K_DIR = ROOT_DIR / "reports_10k"
FIGURES_10K_DIR = REPORTS_10K_DIR / "figures"

CORPUS_10K_PATH = DATA_10K_DIR / "corpus_10k.jsonl"
FETCH_META_10K_PATH = DATA_10K_DIR / "fetch_meta_10k.json"
LIMITATIONS_CACHE_PATH = DATA_10K_DIR / "limitations_cache.jsonl"
BLIND_POOL_10K_PATH = DATA_10K_DIR / "blind_pool_10k.csv"
CORPUS_REPORT_PATH = REPORTS_10K_DIR / "segment1_corpus.md"
STAGE2_REPORT_PATH = REPORTS_10K_DIR / "segment2_stage1_limitations.md"
STAGE3_REPORT_PATH = REPORTS_10K_DIR / "segment3_stage2_pool.md"

# NLI & pooling parameters
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
NLI_MAX_LENGTH = 512
NLI_BATCH_SIZE = 32
NLI_TEMPERATURE = 2.0
MIN_SENTENCE_CHARS = 30
MIN_TITLE_CHARS = 50
POOL_DEPTH_10K = 10
RANDOM_SEED_10K = 42

# arXiv collection parameters
MAX_PAPERS_PER_QUERY = 550
ARXIV_PAGE_SIZE = 100
ARXIV_DELAY_SECONDS = 3.0
ARXIV_NUM_RETRIES = 5
LOW_VOLUME_THRESHOLD = 300

# Retrieval parameters
STAGE1_TOP_K = 100
QE_WEIGHT = 0.6
CONTRASTIVE_LEXICON = [
    "limitation",
    "limitations",
    "fails",
    "failure",
    "degrades",
    "degradation",
    "drawback",
    "drawbacks",
    "underperforms",
    "hallucination",
    "hallucinations",
    "vulnerability",
    "collapse",
    "bottleneck",
    "shortcoming",
    "imbalance",
    "instability",
    "bias",
    "unfaithful",
    "decreasing",
    "struggles",
    "worse",
    "however",
    "despite",
]

QUERIES_10K = [
    {
        "qid": "Q1",
        "short_name": "CoT",
        "search_query": "Effectiveness and limitations of chain-of-thought (CoT) prompting for LLM reasoning",
        "claim_hypothesis": "Chain-of-thought prompting always improves reasoning accuracy.",
        "arxiv_fetch_query": '(ti:"chain-of-thought" OR abs:"chain-of-thought") AND (cat:cs.CL OR cat:cs.LG OR cat:cs.AI)',
        "narrative": "A passage receives a 2 if it investigates where CoT struggles, such as computational cost, hallucinated/unfaithful reasoning steps, confirmation bias, or degraded performance. It receives a 1 if it applies or extends CoT positively. A 0 is off-topic or cites CoT only as background.",
    },
    {
        "qid": "Q2",
        "short_name": "DPO vs PPO",
        "search_query": "Comparative performance and trade-offs of Direct Preference Optimization (DPO) versus PPO-based RLHF",
        "claim_hypothesis": "Direct Preference Optimization is stable and outperforms PPO without drawbacks.",
        "arxiv_fetch_query": '(ti:"Direct Preference Optimization" OR abs:"Direct Preference Optimization") AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "Look for evidence of DPO's drawbacks (2), such as distribution shift vulnerabilities, gradient imbalance, likelihood displacement, or underperforming PPO. Confirmations of DPO's parity, extensions, surveys, or efficiency receive a 1. Off-topic or passing mentions receive a 0.",
    },
    {
        "qid": "Q3",
        "short_name": "LoRA",
        "search_query": "Performance trade-offs of Low-Rank Adaptation (LoRA) compared to full-parameter fine-tuning",
        "claim_hypothesis": "Low-Rank Adaptation always matches full-parameter fine-tuning performance.",
        "arxiv_fetch_query": '(ti:"LoRA" OR abs:"Low-Rank Adaptation") AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "Passages highlighting scenarios or theory where LoRA falls short of full fine-tuning (convergence issues, domain shifts, continual learning forgetting, rank limits) receive a 2. Passages showing LoRA extensions or parity with full fine-tuning receive a 1. Off-topic or incidental training mentions receive a 0.",
    },
    {
        "qid": "Q4",
        "short_name": "RAG",
        "search_query": "Impact of Retrieval-Augmented Generation (RAG) on hallucination rates and factual accuracy",
        "claim_hypothesis": "Retrieval-Augmented Generation eliminates factual hallucinations.",
        "arxiv_fetch_query": '(abs:"Retrieval-Augmented Generation" AND (abs:"hallucination" OR abs:"factual" OR abs:"faithfulness")) AND (cat:cs.CL OR cat:cs.LG OR cat:cs.AI)',
        "narrative": "Grade 2 goes to passages demonstrating RAG's limitations, such as persistent hallucinations, ignoring retrieved context, false-premise failures, or distraction by irrelevant chunks. Grade 1 goes to standard RAG applications, detectors, or positive improvements. Grade 0 is off-topic or passing mentions.",
    },
    {
        "qid": "Q5",
        "short_name": "Attention Faithfulness",
        "search_query": "Faithfulness and interpretability of attention weights in Transformer architectures",
        "claim_hypothesis": "Attention weights provide a faithful and reliable explanation of model predictions.",
        "arxiv_fetch_query": '(abs:"attention weights" OR abs:"attention maps" OR ti:"attention") AND (abs:"interpretability" OR abs:"explainability" OR abs:"faithful") AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "A 2 is awarded to passages showing that attention weights do not correlate well with feature importance, are non-identifiable, or can be misleading. A 1 is awarded to papers using attention weights successfully as explanations or heatmaps. A 0 is off-topic.",
    },
    {
        "qid": "Q6",
        "short_name": "Scaling Laws",
        "search_query": "Predictability of downstream task performance as language model size scales",
        "claim_hypothesis": "Downstream language model performance improves predictably as model size scales.",
        "arxiv_fetch_query": '(abs:"scaling law" OR abs:"scaling laws" OR abs:"inverse scaling" OR abs:"emergent abilities") AND (abs:"language model" OR abs:"LLM") AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "Passages describing inverse scaling, broken scaling predictions, or questioning emergent/predictable downstream performance score a 2. Papers confirming or fitting standard predictable scaling laws score a 1. Off-topic passages score a 0.",
    },
    {
        "qid": "Q7",
        "short_name": "Synthetic Data",
        "search_query": "Effects of training smaller language models on synthetic data generated by larger LLMs",
        "claim_hypothesis": "Training language models on LLM-generated synthetic data improves performance without degradation.",
        "arxiv_fetch_query": '(abs:"synthetic data" AND (abs:"language model" OR abs:"LLM" OR abs:"model collapse")) AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "Discussions of model collapse, loss of diversity, bias amplification, or compounding errors when training on synthetic data score a 2. Successful synthetic data generation or training pipelines score a 1. Off-topic passages score a 0.",
    },
    {
        "qid": "Q8",
        "short_name": "Cosine Similarity",
        "search_query": "Appropriateness of cosine similarity for evaluating dense text embeddings",
        "claim_hypothesis": "Cosine similarity is an unbiased and optimal metric for comparing dense text embeddings.",
        "arxiv_fetch_query": '(abs:"cosine similarity" AND (abs:"embedding" OR abs:"embeddings" OR abs:"anisotropy" OR abs:"retrieval")) AND (cat:cs.CL OR cat:cs.LG OR cat:cs.IR)',
        "narrative": "Passages identifying flaws in cosine similarity (representation degeneration, anisotropy, frequency bias, or arbitrary scaling artifacts) score a 2. Papers simply using cosine similarity for standard retrieval or similarity evaluation score a 1. Passing mentions score a 0.",
    },
    {
        "qid": "Q9",
        "short_name": "RLHF Alignment Tax",
        "search_query": "Impact of RLHF alignment on a base model's core capabilities (the 'Alignment Tax')",
        "claim_hypothesis": "RLHF alignment improves helpfulness and safety without degrading core model capabilities.",
        "arxiv_fetch_query": '(abs:"RLHF" OR abs:"reinforcement learning from human feedback") AND (abs:"alignment" OR abs:"alignment tax" OR abs:"forgetting" OR abs:"capabilities" OR abs:"calibration") AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "A 2 is awarded if a passage shows how RLHF degrades core reasoning, coding, calibration, diversity, or knowledge recall. A 1 supports instances where RLHF improves alignment without centering on capability degradation. Off-topic passages score a 0.",
    },
    {
        "qid": "Q10",
        "short_name": "MoE",
        "search_query": "Inference efficiency and generation quality trade-offs in Mixture of Experts (MoE) architectures",
        "claim_hypothesis": "Mixture of Experts improves efficiency without degrading generation quality.",
        "arxiv_fetch_query": '(ti:"Mixture of Experts" OR abs:"Mixture-of-Experts" OR abs:"Mixture of Experts") AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "Passages detailing training instabilities, memory overhead, expert routing collapse, lack of true specialization, or quality drops score a 2. Passages supporting standard MoE efficiency gains or applications score a 1. Off-topic passages score a 0.",
    },
    {
        "qid": "Q11",
        "short_name": "Long-Context LLMs",
        "search_query": "Effective context utilization and retrieval accuracy across long-context language model windows",
        "claim_hypothesis": "Long-context language models utilize information uniformly across their full context window.",
        "arxiv_fetch_query": '(abs:"long-context" OR abs:"long context") AND (abs:"language model" OR abs:"LLM") AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "Grade 2 for lost-in-the-middle degradation, effective context length falling far short of nominal windows, or reasoning decay with input length. Grade 1 for context-extension methods or long-context benchmarks reporting strong performance. Grade 0 for off-topic.",
    },
    {
        "qid": "Q12",
        "short_name": "LLM-as-a-Judge",
        "search_query": "Reliability and evaluation validity of using large language models as automated judges",
        "claim_hypothesis": "Large language models serve as unbiased and reliable automated evaluators.",
        "arxiv_fetch_query": '(abs:"LLM-as-a-judge" OR (abs:"language model" AND abs:"judge" AND abs:"evaluation")) AND (cat:cs.CL OR cat:cs.LG OR cat:cs.AI)',
        "narrative": "Grade 2 for empirical evidence of position bias, verbosity bias, self-preference, adversarial vulnerability, or weak human alignment in LLM judges. Grade 1 for papers applying or building LLM-judge frameworks positively. Grade 0 for passing mentions.",
    },
    {
        "qid": "Q13",
        "short_name": "Post-Training Quantization",
        "search_query": "Accuracy and reasoning trade-offs of low-bit quantization in large language models",
        "claim_hypothesis": "Low-bit post-training quantization preserves full-precision reasoning and accuracy in LLMs.",
        "arxiv_fetch_query": '(abs:"quantization" AND (abs:"large language model" OR abs:"LLM")) AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "Grade 2 for studies demonstrating that low-bit quantization degrades multi-step reasoning, calibration, knowledge recall, or safety/factuality. Grade 1 for quantization methods claiming near-lossless compression or speedups. Grade 0 for off-topic.",
    },
    {
        "qid": "Q14",
        "short_name": "In-Context Learning",
        "search_query": "Effectiveness and stability of few-shot in-context learning in large language models",
        "claim_hypothesis": "Few-shot in-context learning reliably adapts language models regardless of prompt formatting.",
        "arxiv_fetch_query": '(abs:"in-context learning" AND (abs:"language model" OR abs:"LLM")) AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "Grade 2 for brittleness to exemplar ordering, prompt templates, spurious label cues, or failure to override pretraining priors in-context. Grade 1 for methods applying or improving few-shot ICL. Grade 0 for off-topic.",
    },
    {
        "qid": "Q15",
        "short_name": "Test-Time Compute Scaling",
        "search_query": "Effectiveness and efficiency trade-offs of test-time compute scaling for LLM reasoning",
        "claim_hypothesis": "Scaling test-time compute consistently improves LLM reasoning efficiency and accuracy.",
        "arxiv_fetch_query": '(abs:"test-time scaling" OR abs:"test-time compute" OR abs:"inference-time scaling" OR abs:"inference-time compute" OR abs:"overthinking") AND (abs:"reasoning" OR abs:"LLM" OR abs:"language model") AND (cat:cs.CL OR cat:cs.LG OR cat:cs.AI)',
        "narrative": "Grade 2 for overthinking, accuracy degradation under larger thinking budgets, diminishing returns, or severe compute-efficiency bottlenecks. Grade 1 for methods boosting accuracy via test-time scaling. Grade 0 for off-topic.",
    },
    {
        "qid": "Q16",
        "short_name": "Speculative Decoding",
        "search_query": "Inference speedup and throughput trade-offs of speculative decoding in large language models",
        "claim_hypothesis": "Speculative decoding consistently accelerates LLM inference without throughput bottlenecks.",
        "arxiv_fetch_query": '(ti:"speculative decoding" OR abs:"speculative decoding") AND (cat:cs.CL OR cat:cs.LG OR cat:cs.AI)',
        "narrative": "Grade 2 for acceptance-rate collapse, large-batch throughput degradation, memory-bandwidth limits, or verification overhead bottlenecks. Grade 1 for speculative decoding algorithms reporting speedups. Grade 0 for off-topic.",
    },
    {
        "qid": "Q17",
        "short_name": "Intrinsic Self-Correction",
        "search_query": "Effectiveness of intrinsic self-correction and self-refinement in large language models",
        "claim_hypothesis": "Large language models can reliably self-correct their reasoning errors without external feedback.",
        "arxiv_fetch_query": '(abs:"self-correction" OR abs:"self-refinement" OR abs:"self-refine" OR abs:"self-critique") AND (abs:"language model" OR abs:"LLM") AND (cat:cs.CL OR cat:cs.LG OR cat:cs.AI)',
        "narrative": "Grade 2 for evidence that intrinsic self-correction fails without external/oracle feedback, flips correct answers to incorrect ones, or amplifies sycophancy. Grade 1 for self-refinement frameworks reporting gains. Grade 0 for off-topic.",
    },
    {
        "qid": "Q18",
        "short_name": "LLM Machine Unlearning",
        "search_query": "Effectiveness and robustness of machine unlearning in large language models",
        "claim_hypothesis": "Machine unlearning permanently removes targeted knowledge from LLMs while preserving general utility.",
        "arxiv_fetch_query": '(abs:"machine unlearning" OR abs:"unlearning") AND (abs:"language model" OR abs:"LLM") AND (cat:cs.CL OR cat:cs.LG OR cat:cs.CR)',
        "narrative": "Grade 2 for shallow forgetting, knowledge recovery via probing/relearning/jailbreaks, or severe collateral utility degradation. Grade 1 for unlearning algorithms reporting successful forgetting. Grade 0 for off-topic.",
    },
    {
        "qid": "Q19",
        "short_name": "Multi-Agent Debate",
        "search_query": "Effectiveness and cost trade-offs of multi-agent debate and collaboration in LLMs",
        "claim_hypothesis": "Multi-agent LLM debate reliably outperforms single-agent reasoning and majority voting.",
        "arxiv_fetch_query": '(abs:"multi-agent debate" OR (abs:"multi-agent" AND (abs:"debate" OR abs:"collaboration") AND (abs:"LLM" OR abs:"language model"))) AND (cat:cs.CL OR cat:cs.LG OR cat:cs.AI)',
        "narrative": "Grade 2 for inter-agent sycophancy, error amplification, failing to outperform simple majority voting/self-consistency, or prohibitive token overhead. Grade 1 for multi-agent debate frameworks reporting accuracy gains. Grade 0 for off-topic.",
    },
    {
        "qid": "Q20",
        "short_name": "Knowledge Distillation",
        "search_query": "Effectiveness and generalization trade-offs of knowledge distillation into smaller language models",
        "claim_hypothesis": "Knowledge distillation transfers frontier reasoning capabilities cleanly into smaller language models.",
        "arxiv_fetch_query": '(abs:"knowledge distillation" AND (abs:"large language model" OR abs:"LLM")) AND (cat:cs.CL OR cat:cs.LG)',
        "narrative": "Grade 2 for shallow style imitation, out-of-distribution generalization gaps, capacity mismatch, or calibration/hallucination regressions in distilled student models. Grade 1 for distillation pipelines reporting strong student benchmarks. Grade 0 for off-topic.",
    },
]

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def ensure_dirs_10k() -> None:
    """Create full-scale study directories without modifying archived directories."""
    for directory in (DATA_10K_DIR, RAW_BY_QUERY_DIR, RUNS_10K_DIR, REPORTS_10K_DIR, FIGURES_10K_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization preserving hyphenated technical tokens."""
    if not text:
        return []
    return _TOKEN_PATTERN.findall(text.lower())
