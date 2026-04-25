# unsloth-openai — Inference Server Plan

> Produced via the [idea-refine](https://github.com/addyosmani/agent-skills/blob/main/skills/idea-refine/SKILL.md) skill:
> structured divergent → convergent thinking to turn a vague concept into a concrete, buildable proposal.

---

## Problem Statement

**How Might We** expose Unsloth's optimised LLM inference engine through a standard
OpenAI-compatible REST API, so that developers who have fine-tuned models with Unsloth
can self-host inference as a **drop-in replacement** for existing OpenAI API consumers —
without changing a single line of client code?

---

## Idea Exploration (Divergent Phase)

The following variations were considered before converging on a direction.

| # | Variation | Lens |
|---|-----------|------|
| 1 | **Thin FastAPI wrapper** — direct Unsloth `FastLanguageModel` + FastAPI, zero extra infra | Simplification (10× simpler) |
| 2 | **vLLM backend + Unsloth quantised models** — export to GGUF/GPTQ, serve via vLLM's built-in OpenAI server | Combination |
| 3 | **Streaming-first server** — SSE streaming as the primary design constraint, non-streaming as a fallback | Constraint focus |
| 4 | **Multi-model registry** — load N fine-tuned models, route by `model` field in request | 10× version |
| 5 | **Docker-first** — `docker run -p 8000:8000 unsloth-openai` is the entire UX | Audience shift (ops-first) |
| 6 | **LiteLLM proxy integration** — register Unsloth as a custom backend inside LiteLLM | Combination / Inversion |
| 7 | **Function-calling complete** — tool use + structured outputs from day one | Feature-complete bet |

---

## Recommended Direction

**Direction: Thin FastAPI wrapper (Variation 1) as MVP, with a clear path to Docker + multi-model (Variations 4–5).**

A minimal FastAPI server that:
1. Loads a single Unsloth model at startup via a config file.
2. Implements the core OpenAI v1 endpoints: `/v1/models`, `/v1/completions`, and `/v1/chat/completions`.
3. Supports both streaming (SSE) and non-streaming responses.
4. Returns OpenAI-schema-compliant JSON so that any OpenAI client library works unchanged.

This direction was chosen over the vLLM hybrid because it directly uses Unsloth's own
inference path (preserving its memory and speed advantages) and because vLLM already
solves the "serve a HuggingFace model via OpenAI API" problem well enough that
differentiating value must come from tight Unsloth integration, not a thin adapter.

---

## Key Assumptions to Validate

- [ ] **Unsloth inference API is stable** — `FastLanguageModel.for_inference()` and
  `model.generate()` behave like standard HuggingFace `generate()` and are usable
  without the training infrastructure.  *Validate: run a local generation loop against
  a small quantised model before wiring FastAPI.*
- [ ] **GPU availability is a given for users** — Unsloth requires CUDA; there is no
  CPU-fallback story at MVP.  *Validate: confirm hardware requirements in the README and
  test on a CUDA-capable machine.*
- [ ] **OpenAI v1 chat completions is the right interface** — not Anthropic Messages,
  not Ollama's custom format.  *Validate: check what format existing Unsloth users'
  downstream tooling expects (LangChain, LlamaIndex, Open WebUI all speak OpenAI v1).*
- [ ] **Single-model serving is sufficient for MVP** — one model per server process,
  identified by a configurable `model` name.  *Validate: user interviews / GitHub issues.*
- [ ] **Streaming via SSE is feasible with Unsloth's `generate()`** — HuggingFace's
  `TextIteratorStreamer` works with Unsloth models.  *Validate: spike with a 7B model.*

---

## MVP Scope

### In

| Component | Description |
|-----------|-------------|
| `src/server.py` | FastAPI application entry point; lifespan model loading |
| `src/inference.py` | Unsloth model load (`FastLanguageModel`) + streaming/non-streaming `generate()` |
| `src/schemas.py` | Pydantic models mirroring the OpenAI v1 request/response shapes |
| `src/config.py` | Pydantic-settings config (model path, device, dtype, port) |
| `config.yaml` | Default user-facing configuration file |
| `requirements.txt` | `unsloth`, `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings` |
| `README.md` | Quick-start: install → configure → run → test with `curl` |

### Endpoints

| Endpoint | Method | Notes |
|----------|--------|-------|
| `/v1/models` | GET | Returns a single model entry matching the configured model name |
| `/v1/completions` | POST | Legacy completions; maps `prompt` → chat message |
| `/v1/chat/completions` | POST | Primary endpoint; supports `stream: true/false` |
| `/health` | GET | Returns `{"status": "ok"}` for load-balancer / Docker health checks |

### Request / Response compatibility target

Follows [OpenAI OpenAPI spec](https://github.com/openai/openai-openapi) v1:
`ChatCompletionRequest` / `ChatCompletionResponse` / `ChatCompletionChunk` (for streaming).

---

## Not Doing (and Why)

| Not Building | Reason |
|---|---|
| `/v1/embeddings` | Requires a separate embedding model; different use-case, adds scope without proving core value |
| Function calling / tool use | Complex prompt engineering + response parsing; post-MVP once core completions are solid |
| `/v1/fine-tuning` | This is an **inference** server; training stays with Unsloth's existing notebook workflow |
| Multi-model hot-swap at MVP | Adds per-request routing, memory management, and model-lifecycle complexity; tackle in v0.2 |
| Authentication / API keys | Not needed for local/self-hosted MVP; add before any public deployment |
| Web UI / chat interface | Out of scope — API server only; Open WebUI or similar can sit in front |
| Quantisation management | Users are expected to bring an already-quantised model (GGUF / AWQ / 4-bit bnb) |

---

## Proposed File Structure

```
unsloth-openai/
├── plan.md                  ← this file
├── README.md
├── requirements.txt
├── config.yaml              ← user-facing model config
└── src/
    ├── __init__.py
    ├── server.py            ← FastAPI app + lifespan
    ├── inference.py         ← Unsloth load + generate
    ├── schemas.py           ← OpenAI-compatible Pydantic models
    └── config.py            ← Pydantic-settings
```

---

## Open Questions

- **Which Unsloth model format is primary?** 4-bit BitsAndBytes (train-time default),
  GGUF (portable), or AWQ? Each has different `FastLanguageModel.from_pretrained()` flags.
- **How should `max_tokens` interact with Unsloth's sequence-length configuration?**
  Unsloth sets `max_seq_length` at load time; is truncation or an error the right behaviour
  when a request exceeds it?
- **vLLM compatibility path**: Should the server optionally delegate to vLLM when
  it's installed, keeping Unsloth's own `generate()` as the fallback?
- **Concurrency model**: `generate()` is synchronous/blocking — do we use a thread pool
  (`run_in_executor`) or a request queue for concurrent requests at MVP?
- **Versioning / model aliasing**: Users will want to request by a short alias
  (e.g. `"my-llama-3-finetuned"`) rather than a full filesystem path — how is that mapping
  configured?

---

## Phased Roadmap

| Phase | Deliverable | Key additions over previous phase |
|-------|-------------|-----------------------------------|
| **v0.1 MVP** | Single-model FastAPI server | Core endpoints, streaming, README |
| **v0.2 Ops** | Docker image + health checks + API key auth | `Dockerfile`, `docker-compose.yml`, Bearer token middleware |
| **v0.3 Multi-model** | Model registry + per-request routing | Hot-load second model, `GET /v1/models` returns all registered models |
| **v0.4 Functions** | Function calling / tool use | Tool schema parsing, parallel tool call responses |
| **v0.5 Embeddings** | `/v1/embeddings` via a companion embedding model | Separate model lifecycle, cosine-similarity test |

---

## References

- [Unsloth Inference & Deployment docs](https://unsloth.ai/docs/basics/inference-and-deployment/unsloth-inference)
- [OpenAI OpenAPI spec](https://github.com/openai/openai-openapi)
- [idea-refine skill](https://github.com/addyosmani/agent-skills/blob/main/skills/idea-refine/SKILL.md)
- [Addy Osmani agent-skills](https://github.com/addyosmani/agent-skills)
- [agent-skills Copilot integration guide](https://github.com/addyosmani/agent-skills/blob/main/docs/copilot-setup.md)
