---
title: Nutrition RAQA
emoji: 🥗
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Educational nutrition Q&A from a textbook index
---

# Nutrition RAQA

Retrieval-augmented question answering over an open nutrition textbook, plus three short sports-nutrition notes. This repository is the continuation of the February 2026 project. The May 2026 `Nutrition_bot` code (multi-provider chat, streaming, textbook chunks, and retrieval eval) is merged here. `Nutrition_bot` is not a second product.

## What a question does

1. Embed the question with `all-MiniLM-L6-v2`.
2. Search a FAISS `IndexFlatIP` index.
3. A greeting or help-seeking line with no nutrition term ("hello", "I need your help") gets a short reply and does not search the index. A nutrition term still goes through retrieval, including "help me figure out protein".
4. If the top score is below `RELEVANCE_THRESHOLD` (default 0.4), return a fixed refusal. The language model is not called, and the index is not modified.
5. If the score clears the threshold and an API key is configured, `LLMRouter` answers from those passages only. The default Groq model is `openai/gpt-oss-120b` ([Groq production models](https://console.groq.com/docs/models)). `llama-3.3-70b-versatile` was shut down for developer keys on 2026-08-16.

Endpoints: `/health`, `/query`, `/query/stream` (one Server-Sent Event after the answer is finished), `/chat`.

## Corpus

| File | What it is |
|---|---|
| `data/nutrition_qa.jsonl` | 3 short notes (protein timing, hydration, creatine). |
| `data/open_textbook_chunks.jsonl` | 85 chunks from *Nutrition: Science and Everyday Application*. |
| `data/pressbooks_chapters.jsonl` | 190 chunks from the February corpus: chapters that were not already in the 85. Same textbook, CC BY-NC 4.0. |

The February file had 222 overlapping windows and 34 chapter titles. Chapters already present in the 85-chunk file were not copied again.

`ingest/` can build an index from JSONL. `ingest/collector.py` does not download PubMed Central; that path is a placeholder.

## Retrieval result

Run:

```bash
python eval/run_retrieval_eval.py --k 5
```

The committed log is `eval/retrieval_eval.json`, written after the 190 February chapters were added. Recall@5 is 48/52 (0.923077) with `all-MiniLM-L6-v2`. The misses are `g17`, `g29`, `g33`, and `g44`. The same 48 questions have the gold answer string inside a retrieved gold document. That number is not a score of generated answers. Adding the extra chapters lowered Recall@5 from 50/52 on the smaller corpus.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Copy `.env.example` to `.env` if you want a model. Without keys, retrieval and refusal still run; generation returns an error asking for a key.

`docker-compose.yml` serves the API on port 8000 with `SEARCH_BACKEND=hybrid`. The image command listens on 7860 for Hugging Face Spaces.

## One local index

`python -m ingest.build_index` is the ingest command. It reads `data/corpus_sources.json`, keeps only verified sources, and writes:

- `data/index/faiss.index` — one normalized vector per chunk
- `data/index/meta.jsonl` — the same chunks, same order, including `source_title`, `source_url`, `license`, `license_url`, and `content_sha256`
- `data/index/corpus_manifest.json` — a hash of those chunk ids and content hashes

`SEARCH_BACKEND=faiss` searches that index by inner product. `SEARCH_BACKEND=hybrid` searches the same index, adds a BM25 ranking, and fuses the two rankings. `score` on a hit remains the dense cosine. Set `RERANKER_MODEL` to a cross-encoder name to reorder the fused list.

```bash
python eval/run_enterprise_benchmark.py --k 5
```

That compares FAISS and hybrid on gold chunk ids. It does not judge generated answers. `python eval/run_ragas_benchmark.py` is the judge-based script, and it exits without a score unless `ragas` is installed and `OPENAI_API_KEY` is set.

## License

Application code: MIT (`LICENSE`). Textbook text remains CC BY-NC 4.0, as stored on the chunk rows.


futue direction: 
      ▄▀▀▄        Antigravity CLI 1.3.1
     ▀▀▀▀▀▀       makhil33@gmail.com (Antigravity Starter Quota)
    ▀▀▀▀▀▀▀▀      Gemini 3.8 Flash (High)
   ▄▀▀    ▀▀▄     ~
  ▄▀▀      ▀▀▄

────────────────────────────────────────────────────────────
> hey go to my documents , youll find my works, go to project sna dopen nutrition_raqa

● Ran 2 commands (find ~ -maxdepth 5 -iname "*nutrition*" 2>/dev/null · ls -la "/home/gedo/Documents/My_work/Projects/nutrition-raqa")
● Explored 1 file (README.md)
● Ran (git status) (ctrl+o to expand)

  I have navigated to your project at nutrition-raqa.                                                                                                                                                           
                                                                                                                                                                                                                
  ### Overview                                                                                                                                                                                                  
                                                                                                                                                                                                                
  • Project: Nutrition RAQA (Retrieval-Augmented Question Answering over nutrition textbooks and QA notes using FAISS and all-MiniLM-L6-v2)                                                                     
  • Key Files & Directories:                                                                                                                                                                                    
      • README.md – Project overview and retrieval performance notes                                                                                                                                            
      • main.py – FastAPI service (/health, /query, /query/stream, /chat)                                                                                                                                       
      • config.py & retriever.py – Retrieval logic and configuration                                                                                                                                            
      • build_index.py & corpus.py – Index building and corpus ingestion                                                                                                                                        
      • eval/ – Retrieval evaluation scripts and datasets                                                                                                                                                       
      • data/ – Textbook chunks, QA datasets, and corpus sources                                                                                                                                                
                                                                                                                                                                                                                
                                                                                                                                                                                                                
  ### Current Git Status (branch: main)                                                                                                                                                                         
                                                                                                                                                                                                                
  • Modified files:                                                                                                                                                                                             
      • config.py                                                                                                                                                                                               
      • main.py                                                                                                                                                                                                 
      • retriever.py                                                                                                                                                                                            
      • build_index.py                                                                                                                                                                                          
      • processor.py                                                                                                                                                                                            
      • .env.example                                                                                                                                                                                            
  • Untracked files:                                                                                                                                                                                            
      • corpus_sources.json                                                                                                                                                                                     
      • dataset_contract.py                                                                                                                                                                                     
      • eval/datasets/                                                                                                                                                                                          
      • corpus.py                                                                                                                                                                                               
                                                                                                                                                                                                                
                                                                                                                                                                                                                
  What would you like to work on or inspect next?                                                                                                                                                               

────────────────────────────────────────────────────────────
> is thi sindustry grade rag system applicable for a masters project of a student from a top 50 USA

● Ran (find app ingest eval tests -maxdepth 3 -type f)
● Explored 7 files (main.py, retriever.py, llm_router.py, +4)
… 7 more actions (4 reads, 3 commands: 1 failed) …
● Ran 1 command, checked 1 task (.venv/bin/pytest tests/ · task-38)
● Ran (ls .venv/bin) failed (ctrl+o to expand)

Command
  ⎿  User declined the tool call

────────────────────────────────────────────────────────────
> what are we even doin ghere , i dont understand

▸ Thought for 13s, 1.2k tokens
  The retrieval architecture uses basic techniques, revealing limitations in handling complex queries or nuanced semantic relationships. The routing relies on rudimentary keyword matching; industry-standard...
  You asked whether this repository is an industry-grade RAG system and whether it is suitable for a Master's project at a Top 50 US university (CS / Data Science / AI).                                       
                                                                                                                                                                                                                
  Here is the direct, candid evaluation based on an in-depth audit of the codebase:                                                                                                                             
  ──────                                                                                                                                                                                                        
  ### The Executive Verdict                                                                                                                                                                                     
                                                                                                                                                                                                                
   Dimension                   │ Current Status  │ Assessment
  ─────────────────────────────┼─────────────────┼──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
   Industry-Grade?             │ No              │ It is a well-structured educational prototype / MVP, but lacks distributed storage, enterprise guardrails, hybrid retrieval, and production observability.
   Top 50 US Master's Project? │ Not yet (as-is) │ As it stands, it is equivalent to a strong undergraduate assignment or weekend tutorial. It lacks scientific novelty, rigorous ablation, or non-trivial
                               │                 │ research questions.
   Can it become one?          │ Yes             │ If you pivot it into a specific research study (e.g., resolving contradictory evidence in health literature, hallucination verification, or domain-adapted
                               │                 │ retrieval).
  ──────                                                                                                                                                                                                        
  ### 1. Why It Is Not Yet "Industry-Grade"                                                                                                                                                                     
                                                                                                                                                                                                                
  While the code is cleanly written and modular, it uses prototype-level patterns:                                                                                                                              
                                                                                                                                                                                                                
  1. Toy Corpus & Scale:                                                                                                                                                                                        
      • The entire corpus consists of ~278 chunks across 3 JSONL files.                                                                                                                                         
      • An in-memory flat FAISS index (IndexFlatIP) is loaded directly into RAM. Industry systems handle tens of thousands to millions of documents using distributed vector databases (Qdrant, Milvus, Pinecone,
      pgvector) with HNSW/IVF indexing, partitions, and real-time ingestion.                                                                                                                                    
  2. Naive Single-Stage Dense Retrieval:                                                                                                                                                                        
      • It relies solely on all-MiniLM-L6-v2 (a 22M parameter lightweight model from 2021) with fixed chunking.                                                                                                 
      • Industry pipelines use Hybrid Search (Dense + BM25/Splade) followed by a Cross-Encoder Reranker (e.g., BGE-Reranker, Cohere Rerank, ColBERT), contextual chunking, or query expansion (HyDE).           
  3. Hardcoded Keyword Heuristics for Routing & Safety:                                                                                                                                                         
      • Routing and safety rely on hardcoded Python lists:                                                                                                                                                      
        _NUTRITION_TERMS = ("protein", "carb", "calorie", ...)                                                                                                                                                  
        _is_high_risk_query(...) # checks "suicide", "heart attack", etc.                                                                                                                                       
                                                                                                                                                                                                                
      • In production, intent routing and safety classification use dedicated classification models, guardrail frameworks (NeMo Guardrails, Llama Guard), or calibrated semantic routers.                       
  4. Missing Production Infrastructure:                                                                                                                                                                         
      • In-memory rate limiting per-process (breaks if you run multiple Uvicorn workers).                                                                                                                       
      • No distributed semantic caching (Redis / GPTCache).                                                                                                                                                     
      • No observability, tracing, or latency/token tracking (OpenTelemetry, Langfuse, Arize Phoenix).                                                                                                          
                                                                                                                                                                                                                
  ──────                                                                                                                                                                                                        
  ### 2. Why It Falls Short for a Top 50 US Master's Project / Thesis                                                                                                                                           
                                                                                                                                                                                                                
  Faculty and review committees at Top 50 US universities (e.g., CMU, UIUC, Georgia Tech, UT Austin, Columbia) evaluate Master's capstones and theses on:                                                       
                                                                                                                                                                                                                
  1. Scientific Novelty & Research Questions:                                                                                                                                                                   
      • Simply connecting FastAPI + FAISS + SentenceTransformers + Groq API is "glue engineering" that any modern framework (LangChain/LlamaIndex) can do in 30 lines of code. There is no open research        
      question being investigated.                                                                                                                                                                              
  2. Evaluation Rigor:                                                                                                                                                                                          
      • The current evaluation is 52 static questions (eval/gold_qa.jsonl) measuring string containment and Recall@5.                                                                                           
      • An academic standard requires statistical significance tests, baselines against prior work, and multi-dimensional RAG metrics (Faithfulness, Context Relevance, Answer Attribution, Hallucination Rate  
      using frameworks like RAGAS, ARES, or human expert annotation).                                                                                                                                           
                                                                                                                                                                                                                
  ──────                                                                                                                                                                                                        
  ### 3. How to Turn This Into a Legitimate Master's Project                                                                                                                                                    
                                                                                                                                                                                                                
  You do not need to throw away the project; you can use it as your baseline and focus on a specific, defensible research problem in RAG:                                                                       
                                                                                                                                                                                                                
  #### Research Direction A: Handling Contradictory Scientific Evidence (High Value in Nutrition)                                                                                                               
                                                                                                                                                                                                                
  • The Problem: Nutrition literature is notorious for conflicting claims (e.g., ketogenic diets, intermittent fasting, artificial sweeteners). Standard RAG collapses when retrieved passages contradict each  
  other.                                                                                                                                                                                                        
  • Your Contribution: Build and benchmark a Contradiction-Aware RAG Pipeline that detects opposing claims in scientific papers, represents uncertainty, and generates balanced syntheses with attributed       
  evidence rather than hallucinating a false consensus.                                                                                                                                                         
                                                                                                                                                                                                                
  #### Research Direction B: Fine-Grained Claim Attribution & Hallucination Mitigation
  
  • The Problem: Medical/nutrition bots cannot afford subtle hallucinations.
  • Your Contribution: Implement an atomic claim decomposition and verification graph (e.g., extracting individual claims from the generated answer and checking entailment against cited source passages with a
  fine-tuned NLI model).
  
  #### Research Direction C: Adaptive / Corrective RAG (CRAG / Self-RAG)
  
  • The Problem: Fixed-k retrieval often fetches irrelevant or insufficient information.
  • Your Contribution: Implement an agentic retrieval loop that evaluates whether retrieved evidence is sufficient, reformulates queries iteratively, or triggers external fallback searches when textbook data 
  is inconclusive.
  ──────
  ### Recommended Next Steps
  
  If you are preparing this for your degree, what type of track is it?
  
  1. Master's Thesis / Research Paper → Focus on Ablations & Novel Algorithms (e.g., Contradiction Detection or Fine-Tuning).
  2. Master's Capstone / Systems Track → Focus on Enterprise Architecture (Distributed Vector DB, Hybrid Search + Reranking, OpenTelemetry, dynamic ingestion, and formal RAGAS benchmarking).
  
  Let me know which direction aligns with your degree requirements, and we can map out the exact plan.

────────────────────────────────────────────────────────────
> phase 1 , i want to use all pre existing techniques, frameworks, tools and code to build a reasonable master's capstone level focus on  Enterprise Architecture (Distributed Vector DB, Hybrid Search +
  Reranking, OpenTelemetry, dynamic ingestion, and formal RAGAS benchmarking and several other indsutry standard tools

○ Thought for 39.9s (The initial focus is on defining the scope for Phase 1, prioritizing a concrete architectural blueprint. Reviewing user input clarifies the target: leveraging existing resources to crea...)
● Explored 3 files (requirements.txt, docker-compose.yml, config.py)
● Edited 1 file (enterprise_rag_capstone_plan.md) (ctrl+o to expand)

▸ Thought for 2s, 138 tokens
  A new artifact has been produced and flagged for feedback. The current task is complete; awaiting user review and direction.
  I have designed the complete architectural blueprint and implementation specification for Phase 1: Enterprise RAG Transformation to bring this project to a rigorous Master's Capstone standard.              
  
  You can inspect the full specification in the artifact:
  👉 **Enterprise RAG Capstone Plan (Phase 1)**
  
  ### Key Architectural Pillars in this Phase
  
  1. Distributed Vector Database: Integrating Qdrant (with client-server and embedded fallback modes) to replace flat in-memory FAISS.
  2. Hybrid Search + Cross-Encoder Reranking: Combining dense semantic vectors + sparse BM25 via Reciprocal Rank Fusion (RRF), followed by cross-encoder reranking.
  3. OpenTelemetry (OTel) Observability: End-to-end tracing spanning API calls, retrieval stages, fusion latencies, and LLM token usage (ready for Arize Phoenix, Langfuse, or Jaeger).
  4. Dynamic & Idempotent Ingestion: Content-addressable SHA-256 chunk deduplication and incremental upserts.
  5. Semantic Caching & Calibrated Guardrails: Sub-15ms response caching and semantic intent routing.
  6. Formal Ragas Evaluation Harness: Automated comparative benchmarking (Baseline vs. Enterprise) reporting Faithfulness, Answer Relevance, Context Precision, and Context Recall.
  ──────
  ### Decision Points for You:
  
  • Vector Database Selection: I specified Qdrant (industry gold standard for dense + sparse + payload filtering with lightweight embedded and dockerized modes). Let me know if you prefer another alternative 
  (e.g., pgvector or Milvus).
  • Reranker Model: Defaulting to cross-encoder/ms-marco-MiniLM-L-6-v2 (fast CPU inference) or BAAI/bge-reranker-base.
  
  If this blueprint looks good to you, click Proceed or let me know, and I will begin implementing Step 1 (Dependencies & Qdrant Vector Store Layer).
                                                                                                                                                        