# Agentic RAG for Research Documents

A local research assistant that answers questions across papers and technical documents and returns citations to the passages it used. Built on [A-RAG](https://github.com/Ayanami0730/arag), the agent chooses between keyword search, sentence-level semantic search, and full-passage reads as it follows relationships across sources.

The application uses **Compact + Plan** (`policy="plan", post="none"`) with DeepSeek Flash and CPU MiniLM. Compact puts the shortest unambiguous answer in a separate field. Plan prompts the model to track the requested entity and unresolved relationships through the same agent loop. The API uses this configuration for every turn.

## How it works

```mermaid
flowchart LR
    User --> API[FastAPI]
    API --> Session[Session and run state]
    Session --> Agent[BaseAgent with Compact + Plan]
    Agent <--> Flash[DeepSeek Flash]
    Agent <--> Tools[Keyword, sentence search, full read]
    Tools <--> DB[(SQLite versioned index)]
    Agent --> Evidence[Evidence Store]
    Tools --> Evidence
    Evidence --> Result[Answer, citations and trace]
```

- **Source tracking.** Search matches, returned passages, model-visible excerpts and cited passages have distinct states. Citations resolve to the original document, revision, page or offsets, and the tool events that exposed the text.
- **Local application runtime.** Document updates publish a new index revision in one transaction. Each run uses a consistent snapshot. SQLite persists conversations, partial runs, traces and budget reservations.
- **Controlled inference.** The client checks the request budget before sending each request, reconciles token usage and limits retries. Prior turns resolve references while each answer collects its own evidence.

The upstream project provides the agent loop and core tools. This repository adds the prompt strategies, evidence and application runtime, and evaluation tooling. [System design (Chinese)](research_delivery/docs/system.md)

## Evaluation

All four methods used the same 102 held-out questions from the **MuSiQue-Ans development set**, with 20 candidate passages per question. The application uses a separate multi-document index and session context.

| Method | Answer EM | Answer F1 | Support F1 |
|---|---:|---:|---:|
| Iterative RAG | 37.3% | 41.4% | 75.4% |
| Original A-RAG | 35.3% | 49.0% | 86.7% |
| Compact | 49.0% | 60.5% | 86.5% |
| **Compact + Plan** | **54.9%** | **66.2%** | **86.8%** |

Plan gained **19.6 percentage points in EM** over Original (paired 95% interval **+11.8 to +28.4**). Total tokens increased by 5.2%, while usage-based API cost decreased by 4.0%. Compact showed a clear independent gain. The incremental Plan-versus-Compact interval crossed zero. In a separate application evaluation on five public documents, 17 of 18 fixed checks passed. [Full metrics, ablations and resource use](phase5/TABLES.md) · [Experiment report (Chinese)](research_delivery/docs/experiments.md)

![Answer and evidence scores across the four methods](phase5/figures/overall.svg)

## Quick start

Use Python 3.12, Git and curl on macOS or a POSIX environment with compatible Python wheels. The frozen environment was tested on macOS ARM64. On Windows, use WSL for file locking. Run from the repository root:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python scripts/bootstrap.py
python -m pip install -r environment.lock
python -m pip install --no-deps ./upstream/arag
python -m pip check
cp .env.example .env
```

Set `DEEPSEEK_API_KEY` in your local environment or fill in `.env` for live answers. Model calls send the question and visible text to DeepSeek and are billed. Keep the server on loopback for local use.

```sh
python -m uvicorn research_delivery.app:app --host 127.0.0.1 --port 8765
```

In another terminal, import a local document and create a session. To recreate the five-document demo, run `python scripts/bootstrap.py --corpus` followed by `python -m phase4.seed` while the server is running.

```sh
BASE=http://127.0.0.1:8765
curl -fsS "$BASE/health"
curl -fsS -X PUT "$BASE/documents/notes" -H 'X-Filename: notes.md' --data-binary @notes.md
SID=$(curl -fsS -X POST "$BASE/sessions" | python -c 'import json, sys; print(json.load(sys.stdin)["id"])')
curl -fsS -X POST "$BASE/sessions/$SID/turns" -H 'Content-Type: application/json' \
  -d '{"question":"What is the main result and what evidence supports it?"}'
```

Run and trace records are available at `GET /sessions/{sid}/runs/{rid}` and `GET /sessions/{sid}/runs/{rid}/trace`. See `http://127.0.0.1:8765/docs` or the [OpenAPI schema](research_delivery/checks/openapi.json).

## Repository layout

| Path | Contents |
|---|---|
| `research_delivery/` | Application entry point, integration docs, API schema and release metrics |
| `phase4/` | Runtime, evidence tracking, knowledge store, sessions, tests and demo manifest |
| `phase5/` | Benchmark code, frozen protocol, scored records and figures |
| `phase2/`, `phase3/` | Dependencies of the frozen runtime, baseline code and strategy selection |
| `scripts/` | Pinned resource setup and shared provider code |

After setup, the following checks use no model API:

```sh
python -m unittest discover -s phase4/tests -v
python -m phase5.verify_public
```

The public score records support re-aggregation of metrics and paired intervals. Read the [reproduction guide](docs/REPRODUCING.md) for data acquisition, figure regeneration and the inputs needed for full trace-level auditing.

Citation validation checks that a passage was actually visible to the model. Whether the passage supports a particular claim still requires reading it. Scanned PDFs may need OCR, and the full-vector scan is intended for small document collections.

## Credits and licensing

Project code is MIT-licensed. The three vendored MuSiQue scoring modules retain their upstream CC BY 4.0 terms. The pinned A-RAG checkout declares MIT and the MiniLM model card declares Apache-2.0. [License](LICENSE) · [Third-party notices and citations](THIRD_PARTY.md)
