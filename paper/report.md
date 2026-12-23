# Grounded nutrition question answering with a 1.7B model on a CPU

*Technical report, December 2026.*

## Abstract

We build and evaluate a question-answering system that answers nutrition questions using only an open textbook. It cites the passage behind every claim and refuses questions the textbook does not cover. The whole system runs on a 2-core CPU with no paid API: hybrid retrieval (dense embeddings plus BM25, fused and re-ranked) feeds a 4-bit, 1.7-billion-parameter language model. On 49 hand-written questions, hybrid retrieval with re-ranking puts a passage containing the answer in the top 4 for 93.9% of questions (95% CI 85.7–100%), against 79.6% for dense search alone. The full system answered and cited a source for 49 of 49 questions and refused 10 of 10 off-topic ones, with a median answer time of 2.8 s on a laptop CPU. Every number in this report is produced by one script in `experiments/` and stored in `results/`.

## 1. Problem

General chatbots answer nutrition questions fluently, but they rarely say where an answer comes from, and they answer outside their competence. We want three properties together:

- **Grounded.** Answers come only from a known, citable source.
- **Abstaining.** When the source does not cover a question, the system says so.
- **Cheap to run.** It runs free on commodity CPUs, so anyone can host it.

## 2. System

```
question → safety check → hybrid search → relevance gate → small LLM → answer with [n] citations
```

**Corpus.** We use 34 chapters (about 73,000 words) of *Nutrition: Science and Everyday Application* (CC BY-NC 4.0). A deterministic chunker packs whole sentences into passages of up to 900 characters, with one sentence of overlap. This gives 678 passages (`data/DATASHEET.md`).

**Retrieval.** Dense search embeds passages with all-MiniLM-L6-v2 [1] in an exact inner-product FAISS index [2]. Sparse search uses BM25 [3]. The two rankings are merged with reciprocal rank fusion [4], and a MiniLM cross-encoder [5] re-orders the top 5.

**Relevance gate.** If the best passage's cosine similarity is below 0.4, the system refuses instead of generating. Only the dense score counts here, because BM25 scores are on a different scale and would let keyword-only matches through.

**Generation.** Qwen3-1.7B [6], quantised to 4 bits (Q4_K_M) and served by llama.cpp with its reasoning mode off, receives the numbered passages. It is told to answer only from them and to cite each claim as `[n]`, following the retrieval-augmented generation pattern [7].

**Safety.** A rule-based classifier sends messages that match fixed emergency patterns (self-harm, overdose, heart attack and similar) to a fixed help message, and sends greetings to a short reply. Neither path calls the model.

## 3. Evaluation set-up

**Questions.** The test set has 49 questions written by hand. Each has a short reference answer copied verbatim from the book. A retrieved passage counts as relevant if it contains that text. Because relevance is judged by text and not by passage id, the labels stay valid when chunking changes. The test set also includes 10 off-topic questions, for example sports trivia, coding, and translation.

**Metrics.**
- Recall@4: the share of questions with a relevant passage among the 4 given to the model.
- Recall@1 and MRR@4: how high the first relevant passage ranks.
- For full answers: whether the model answered, whether it cited a passage that was actually retrieved, fact overlap (the share of the reference answer's content words that appear in the answer), the refusal rate on off-topic questions, and latency.
- Intervals are 95% percentile bootstrap intervals (2,000 resamples).

**Hardware.** Latency was measured on an Intel Core Ultra 9 185H laptop CPU, with the same 4-bit model served by Ollama. The deployed container serves it with llama.cpp on 2 vCPUs, so expect it to be slower there.

## 4. Results

**Table 1. Retrieval ablation, k = 4, n = 49** (`results/retrieval.json`)

| Search | Recall@4 (95% CI) | Recall@1 | MRR@4 |
|---|---|---|---|
| Dense only | 0.796 (0.673–0.898) | 0.531 | 0.643 |
| Dense + BM25 (RRF) | 0.918 (0.837–0.980) | 0.612 | 0.738 |
| Dense + BM25 + re-rank (deployed) | **0.939 (0.857–1.000)** | **0.694** | **0.806** |

Adding BM25 recovers 7 of the 10 questions that dense search missed and loses 1. Many of these questions use exact book terms, which keyword search matches better than a small embedding model does. Re-ranking mostly improves ordering: Recall@1 rises from 0.61 to 0.69. The intervals overlap, so with 49 questions the gain from re-ranking is suggestive, not conclusive.

**Table 2. End-to-end answers with Qwen3-1.7B** (`results/answer_quality.json`)

| Measure | Result |
|---|---|
| In-scope questions answered | 49 / 49 |
| Answers citing a retrieved passage | 49 / 49 |
| Fact overlap ≥ 0.5 | 42 / 49 (mean 0.80) |
| Off-topic questions refused | 10 / 10 |
| Latency, median (p95) | 2.8 s (4.6 s); first token 2.3 s |

## 5. Limitations

- **Narrow test set.** All 49 questions come from 5 of the 34 chapters, and one author wrote them. The results describe those chapters and that writing style.
- **Proxy metric.** Fact overlap is a word-level proxy. It misses paraphrases and does not detect unsupported extra claims. Per-question outputs are saved for manual checking.
- **Single run.** Retrieval is deterministic. Generation was run once at temperature 0.2, with no repeated runs.
- **Rule-based safety.** The crisis and off-topic handling is keyword-based plus the relevance gate. It has not been tested against adversarial prompts.

## 6. Intended use

This is an educational tool. It is not medical advice and not a medical device. Every answer shows its sources and license, and the interface states its limits.

## References

1. N. Reimers and I. Gurevych. Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP*, 2019.
2. J. Johnson, M. Douze and H. Jégou. Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*, 2019.
3. S. Robertson and H. Zaragoza. The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in IR*, 2009.
4. G. V. Cormack, C. L. A. Clarke and S. Büttcher. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR*, 2009.
5. R. Nogueira and K. Cho. Passage re-ranking with BERT. arXiv:1901.04085, 2019.
6. Qwen Team. Qwen3 technical report. arXiv:2505.09388, 2025.
7. P. Lewis et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS*, 2020.
