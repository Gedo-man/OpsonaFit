---
title: Nutrition RAQA
emoji: 🥗
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Cited nutrition answers from an open textbook, free CPU model
---

# Nutrition RAQA

Ask a nutrition question and get a short answer written only from an open nutrition textbook, with every claim tied to a numbered source you can open. If the textbook doesn't cover the question, the assistant says so instead of guessing.

It runs entirely on a CPU with a free 1.7B-parameter model, so it costs nothing to host. Hosted models (Groq, Gemini, Hugging Face) appear in the model picker only if you add a key.

![Answer with sources panel](docs/media/answer-light.png)

| Home | Dark theme | Phone |
|---|---|---|
| ![Home](docs/media/home.png) | ![Dark](docs/media/answer-dark.png) | ![Phone](docs/media/mobile.png) |

## Results

Measured on 49 hand-written questions whose answers are in the textbook (`eval/gold_qa.jsonl`) and 10 off-topic questions.

| What | Result |
|---|---|
| Search finds the right passage in the top 5 (Recall@5, dense search) | **45 / 49 (92%)** |
| Questions answered (not wrongly refused), Qwen3 1.7B | **48 / 49** |
| Answers that cite at least one real source | **48 / 49** |
| Answers containing at least half of the gold answer's key words | **40 / 49** (mean overlap 0.77) |
| Off-topic questions correctly refused | **10 / 10** |
| Time to first word / full answer (median) | 2.5 s / 3.1 s (p95 5.2 s) |

Reproduce with `python eval/run_retrieval_eval.py` and `python -m eval.run_answer_eval`. Latency was measured on a desktop CPU through Ollama; expect it to be slower on a 2-core free Space.

## How it works

```
question ─► safety check ─► hybrid search ─► relevance gate ─► small LLM ─► streamed answer + [n] citations
            (crisis,        (embeddings +    (refuse if best     (llama.cpp,
             greetings)      BM25, fused,     cosine < 0.4)       Qwen3 1.7B)
                             re-ranked)
```

1. **Safety check** (`raqa/safety.py`). Messages about self-harm or eating-disorder crises get a fixed message pointing to real help, and nothing is generated. Greetings get a short reply without searching.
2. **Search** (`raqa/retrieval/`). The textbook is split into 275 passages. Each question is matched by meaning (all-MiniLM-L6-v2 embeddings in a FAISS index) and by keywords (BM25). The two rankings are merged with reciprocal rank fusion, and a small cross-encoder re-ranks the top few.
3. **Relevance gate** (`raqa/pipeline.py`). If even the best passage is not similar enough, the assistant refuses. Only the embedding similarity counts here, so a passage that matched a single keyword can't sneak an off-topic question through.
4. **Answer** (`raqa/llm/`). The passages are numbered and handed to the model with instructions to answer only from them and cite each claim as `[n]`. Every provider (llama.cpp, Ollama, Groq, Gemini, Hugging Face) speaks the same OpenAI-compatible API, so one small client handles them all.
5. **Streaming** (`raqa/api/`). Sources are sent first, then the answer token by token over Server-Sent Events, with keep-alive comments so proxies don't drop slow CPU generations.

The web app (`frontend/`, React + TypeScript + Vite) turns each `[n]` into a button that opens that passage, with its chapter, link and license, in the sources panel.

## Run it

### With Docker (everything included)

```bash
docker build -t nutrition-raqa .
docker run -p 7860:7860 nutrition-raqa
```

Open http://localhost:7860. The image bundles the llama.cpp server, the Qwen3 1.7B model (Q4_K_M, about 1.1 GB), the embedding models and the built search index, so it starts without any network access.

### For development

```bash
python -m venv .venv && . .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# Any OpenAI-compatible model server works. With Ollama:
ollama pull qwen3:1.7b
export LOCAL_LLM_URL=http://127.0.0.1:11434/v1 LOCAL_LLM_MODEL=qwen3:1.7b

uvicorn raqa.main:app --reload --port 8000        # API (builds the index on first run)
cd frontend && npm install && npm run dev         # UI on http://localhost:5173
```

All settings are optional environment variables, listed in [`.env.example`](.env.example).

### On Kubernetes

```bash
helm install raqa deploy/helm/nutrition-raqa
kubectl port-forward svc/raqa-nutrition-raqa 8080:80
```

The chart has startup, readiness and liveness probes, resource limits, an optional Ingress with response buffering turned off for streaming, and an optional secret for provider keys. CI deploys it on a throwaway [kind](https://kind.sigs.k8s.io/) cluster and asks it real questions on every pull request (`.github/workflows/container.yml`, `deploy/smoke_test.py`).

## Free hosting

The live demo runs on a free Hugging Face Space (2 vCPU, 16 GB RAM). Pushing to `main` syncs the repo to the Space, which builds the Dockerfile. The CI image is also published to GitHub Container Registry, so any host that runs a container can serve it.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, passage count and default model |
| `GET /api/models` | Models you can pick |
| `GET /api/about` | Corpus, license and retrieval score |
| `POST /api/ask` | `{"question": "..."}` → answer, sources, model |
| `POST /api/ask/stream` | Same, as Server-Sent Events: `meta`, `sources`, `model`, `token`…, `done` |

## Project layout

```
raqa/          backend: config, safety, pipeline, retrieval, llm providers, API
frontend/      React + Vite web app
ingest/        fetch and chunk the textbook, corpus registry and checksums
eval/          gold questions, retrieval eval, answer eval
deploy/        container start script, Helm chart, smoke test
tests/         unit and API tests with fake retriever and model
```

## Data and license

Answers come from *Nutrition: Science and Everyday Application* ([Open Washington Pressbooks](https://openwa.pressbooks.pub/nutritionscience2e0630/)), licensed CC BY-NC 4.0. Each source in the app links to its chapter. The code is MIT licensed.

This is a general-education tool. It is not medical advice and not for diagnosis, treatment or emergencies.
