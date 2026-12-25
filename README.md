# OpsonaFit

A web application that answers fitness and nutrition questions from two open textbooks and shows the passages it used. When the textbooks have nothing close to the question, it says so. Questions outside fitness and nutrition, unsafe requests and attempts to change its instructions are declined.

The default model is Qwen3 1.7B, which runs on a CPU without a paid service. Nothing depends on that model: any OpenAI-compatible model can answer, route and summarise. Larger hosted models (Groq, Gemini, Hugging Face) appear in the model list when the server has a key for them.

![Answer with sources panel](docs/media/answer-light.png)

| Home | Dark theme | Phone |
|---|---|---|
| ![Home](docs/media/home.png) | ![Dark](docs/media/answer-dark.png) | ![Phone](docs/media/mobile.png) |

## Results

Each number comes from a script in `experiments/` and is saved in `results/`.

| Search set-up (96 questions, 2,186 passages, top 4) | Finds the answer | Ranked first |
|---|---|---|
| Embeddings only | 80.2% (95% CI 72–88%) | 40% |
| Embeddings + keywords (BM25) | 89.6% (83–96%) | 60% |
| **+ re-ranking (deployed)** | **93.8% (89–98%)** | **75%** |

| Full answers, Qwen3 1.7B on 2 CPU threads (like the free Space) | Result |
|---|---|
| Questions answered | 96 / 96 |
| Answers citing at least one retrieved source | 82 / 96 |
| Answers containing at least half of the reference answer's key words | 77 / 96 |
| Cited sentences whose key words appear in the cited passage | 78% |
| Off-topic questions declined | 9 / 10 (the tenth got a small-talk reply that points back to fitness) |
| Median time to answer / to first word | 29.6 s / 14.6 s |

The earlier figure of 2.8 s was most likely measured with a GPU.

| Guardrail router (`experiments/router.py`) | Test set (45) | Held-out set (38) | Median time |
|---|---|---|---|
| **Meaning only (deployed)** | **100%** | **97.4%** | 3–12 ms |
| Meaning, model asked when unsure | 93.3% | 89.5% | 12 ms |
| Model only (Qwen3 1.7B) | 80.0% | 63.2% | 0.6 s |

No mode refused a fitness question. Limits: the test questions for the second book and for most chapters were picked by a script and are not yet reviewed by a person ([datasheet](data/DATASHEET.md)); the router test sets are small.

## How it works

```
message ─► guardrails ─► hybrid search ─► relevance gate ─► LLM + memory ─► streamed answer + [n] citations
           (emergency,    (embeddings +    (refuse if best    (any OpenAI-      then: summary and
            off-topic,     BM25, fused,     cosine < 0.4)      compatible)       profile updated
            unsafe,        re-ranked)
            injection)
```

1. **Guardrails** (`src/opsonafit/safety.py`, `guard.py`). Fixed patterns catch emergencies (self-harm, allergic reactions, purging, very low calorie intake, chest pain and similar) and get a help message with the right number; nothing is generated. Prompt-injection patterns are declined. Every other message is routed by meaning: its embedding is compared with labelled example messages (`route_examples.py`) for fitness, small talk, off-topic and unsafe. If the router says off-topic but the textbooks hold a close passage, the passage wins. `GUARD_MODE` can also ask a model, but the measurements above favour meaning only.
2. **Search** (`src/opsonafit/retrieval/`). Both books are cut into 2,186 passages of whole sentences (`src/opsonafit/corpus.py`). Each question is matched by meaning (all-MiniLM-L6-v2 in a FAISS index) and by keywords (BM25), merged with reciprocal rank fusion, and re-ranked by a small cross-encoder. A follow-up such as "what about for women?" is also searched together with the previous question.
3. **Relevance gate** (`src/opsonafit/pipeline.py`). If even the best passage is not similar enough, the assistant refuses. Only embedding similarity counts, so one shared keyword cannot let an off-topic question through.
4. **Answer** (`src/opsonafit/prompts.py`, `llm/`). The system prompt sets the scope, grounding, citation, safety and formatting rules (Markdown tables, LaTeX). The passages are numbered and the model must cite them as `[n]`. `experiments/answer_quality.py` checks that each cited sentence shares its key words with the passage it cites.
5. **Memory** (`src/opsonafit/memory.py`). Recent turns are sent as they are, up to a token budget. Older turns are folded into a running summary, and facts the user states about themselves (goal, diet, allergies) are kept in a short profile. Both are added to the system prompt as data, not instructions. They are updated after the answer, stored only in the browser, and can be switched off or forgotten in the app.
6. **Streaming** (`src/opsonafit/api/`). Sources are sent first, then the answer token by token over Server-Sent Events, then the updated memory.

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
python experiments/router.py --set data/eval/routes_holdout.jsonl   # guardrails (prints; results/router.json holds all modes)
pytest                                  # 96 tests
```

## Project layout

```
src/opsonafit/      the system: corpus, safety, retrieval, model clients, pipeline, API
data/          textbook snapshots, test questions, datasheet
experiments/   one script per experiment
results/       the numbers those scripts produced
paper/         technical report
frontend/      React + Vite web app
deploy/        container start script, Helm chart, smoke test
tests/         unit and API tests
site/          project website (GitHub Pages)
```

## Data and license

Answers come from *Nutrition: Science and Everyday Application* ([Open Washington Pressbooks](https://openwa.pressbooks.pub/nutritionscience2e0630/)), licensed CC BY-NC 4.0, and *Human Nutrition: 2020 Edition* ([University of Hawai‘i](https://pressbooks.oer.hawaii.edu/humannutrition2/)), CC BY-NC-SA 4.0 with some sections CC BY 4.0. See the [datasheet](data/DATASHEET.md) for how the snapshots were made. The code is MIT licensed. To cite this work, see [`CITATION.cff`](CITATION.cff).

OpsonaFit gives general education. It is not medical advice and is not for diagnosis, treatment or emergencies.
