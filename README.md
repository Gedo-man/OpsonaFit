# OpsonaFit

A web application that answers nutrition questions from an open textbook and shows the passages it used. When the textbook has nothing close to the question, it says so.

The default model is Qwen3 1.7B, which runs on a CPU without a paid service. Larger hosted models (Groq, Gemini, Hugging Face) appear in the model list when the server has a key for them.

![Answer with sources panel](docs/media/answer-light.png)

| Home | Dark theme | Phone |
|---|---|---|
| ![Home](docs/media/home.png) | ![Dark](docs/media/answer-dark.png) | ![Phone](docs/media/mobile.png) |

## Results

From the [technical report](paper/report.md). Each number comes from a script in `experiments/` and is saved in `results/`.

| Search set-up (49 questions, top 4 passages) | Finds the answer | Ranked first |
|---|---|---|
| Embeddings only | 79.6% (95% CI 67–90%) | 53% |
| Embeddings + keywords (BM25) | 91.8% (84–98%) | 61% |
| **+ re-ranking (deployed)** | **93.9% (86–100%)** | **69%** |

| Full answers with Qwen3 1.7B on a CPU | Result |
|---|---|
| Questions answered, with at least one retrieved source cited | 49 / 49 |
| Answers containing at least half of the reference answer's key words | 42 / 49 |
| Off-topic questions correctly refused | 10 / 10 |
| Median time to answer (laptop CPU) | 2.8 s |

Limits: all test questions come from 5 of the 34 chapters, and one author wrote them ([datasheet](data/DATASHEET.md)).

## How it works

```
question ─► safety check ─► hybrid search ─► relevance gate ─► small LLM ─► streamed answer + [n] citations
            (crisis,        (embeddings +    (refuse if best     (llama.cpp,
             greetings)      BM25, fused,     cosine < 0.4)       Qwen3 1.7B)
                             re-ranked)
```

1. **Safety check** (`src/opsonafit/safety.py`). Messages that match fixed emergency patterns (self-harm, overdose, heart attack and similar) get a fixed message that says to call for help, and nothing is generated. Other wording is missed. Greetings get a short reply without searching.
2. **Search** (`src/opsonafit/retrieval/`). The textbook's 34 chapters are cut into 678 passages of whole sentences (`src/opsonafit/corpus.py`). Each question is matched by meaning (all-MiniLM-L6-v2 embeddings in a FAISS index) and by keywords (BM25). The two rankings are merged with reciprocal rank fusion, and a small cross-encoder re-ranks the top few.
3. **Relevance gate** (`src/opsonafit/pipeline.py`). If even the best passage is not similar enough, the assistant refuses. Only the embedding similarity counts here, so one shared keyword cannot let an off-topic question through.
4. **Answer** (`src/opsonafit/llm/`). The passages are numbered and given to the model with instructions to answer only from them and cite them as `[n]`. No later step checks each sentence against its passage. Every provider (llama.cpp, Ollama, Groq, Gemini, Hugging Face) speaks the same OpenAI-compatible API, so one small client handles them all.
5. **Streaming** (`src/opsonafit/api/`). Sources are sent first, then the answer token by token over Server-Sent Events, with keep-alive comments so proxies don't drop slow CPU generations.

The web app (`frontend/`, React + TypeScript + Vite) turns each `[n]` into a button that opens that passage, with its chapter, link and license, in the sources panel.

## Run it

### With Docker (everything included)

```bash
docker build -t opsonafit .
docker run -p 7860:7860 opsonafit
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

uvicorn opsonafit.main:app --reload --port 8000        # API (builds the index on first run)
cd frontend && npm install && npm run dev         # UI on http://localhost:5173
```

All settings are optional environment variables, listed in [`.env.example`](.env.example).

### On Kubernetes

```bash
helm install opsonafit deploy/helm/opsonafit
kubectl port-forward svc/opsonafit 8080:80
```

The chart has startup, readiness and liveness probes, resource limits, an optional Ingress with response buffering turned off for streaming, and an optional secret for provider keys. CI deploys it on a temporary [kind](https://kind.sigs.k8s.io/) cluster and asks it real questions on every pull request (`.github/workflows/container.yml`, `deploy/smoke_test.py`).

## Deployment

When CI passes on `main`, `.github/workflows/deploy-space.yml` uploads the app to Hugging Face Spaces, which builds the Dockerfile. `keep-awake.yml` checks it twice a day. The CI image is also published to GitHub Container Registry. The project website in `site/` is published by `pages.yml`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, passage count and default model |
| `GET /api/models` | Models you can pick |
| `GET /api/about` | Corpus, license and retrieval score |
| `POST /api/ask` | `{"question": "..."}` → answer, sources, model |
| `POST /api/ask/stream` | Same, as Server-Sent Events: `meta`, `sources`, `model`, `token`…, `done` |

## Reproduce the results

```bash
python experiments/retrieval.py         # Table 1: search ablation   -> results/retrieval.json
python experiments/answer_quality.py    # Table 2: full answers      -> results/answer_quality.json
pytest                                  # 45 tests
```

## Project layout

```
src/opsonafit/      the system: corpus, safety, retrieval, model clients, pipeline, API
data/          textbook snapshot, test questions, datasheet
experiments/   one script per experiment
results/       the numbers those scripts produced
paper/         technical report
frontend/      React + Vite web app
deploy/        container start script, Helm chart, smoke test
tests/         unit and API tests
site/          project website (GitHub Pages)
```

## Data and license

Answers come from *Nutrition: Science and Everyday Application* ([Open Washington Pressbooks](https://openwa.pressbooks.pub/nutritionscience2e0630/)), licensed CC BY-NC 4.0. See the [datasheet](data/DATASHEET.md) for how the snapshot was made. The code is MIT licensed. To cite this work, see [`CITATION.cff`](CITATION.cff).

OpsonaFit gives general education. It is not medical advice and is not for diagnosis, treatment or emergencies.
