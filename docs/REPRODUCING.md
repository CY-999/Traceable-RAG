# Reproducing the release

Use the repository root as the working directory. The shell examples assume a POSIX shell and the Python environment from the README.

## Resource inputs

- `scripts/bootstrap.py` checks out A-RAG at `a44de6b2216bf6791979c4b6ac4ae106212fa1a6`, fetches pinned MiniLM assets and checks the model and tokenizer hashes. Install A-RAG from that checkout so the imported agent code and prompt file come from the same commit. The local database starts empty.
- `python scripts/bootstrap.py --corpus` downloads four versioned papers and one upstream README into the ignored corpus directory and verifies all five checksums. Then run `python -m phase4.seed` against the running app to rebuild the demo index. Alternatively, import your own Markdown, UTF-8 text or text-based PDFs. [Corpus manifest](../phase4/corpus/manifest.json)
- `environment.lock` records the tested macOS ARM64 installation. Availability of compatible wheels and exact embedding bytes on other systems can vary. `requirements.lock` is the historical input covered by the experimental freeze.

## Public benchmark check

```sh
python -m phase5.verify_public
python -m phase5.figures
```

The public check recomputes the 408 main and 24 repeat result aggregates, hop strata, and paired bootstrap intervals from numeric score records. Each prediction is represented by a per-question equality class, preserving repeat-run comparisons while keeping answer text local. Chart regeneration uses the aggregate and case tags and may produce different SVG metadata, fonts or object IDs. The Git-tracked SVGs are the original exports. [Frozen protocol](../phase5/protocol.json) · [Selection and input hashes](../phase5/data/selection.json) · [Usage audit summary](../phase5/results/audit.json)

## Rebuild benchmark inputs

The original sampling scripts retrieve the pinned MuSiQue-Ans development file and the A-RAG benchmark question list, then construct fresh per-question pools. Run in a separate checkout when generating new experiment output.

```sh
python scripts/prepare.py
python phase2/prepare_dev.py
python phase3/sample.py
python -m phase5.sample
```

Compare the generated `phase5/data/manifest.json` with the public selection's ordered IDs, repeat IDs, task hash and label hash. Index file hashes may vary with platform and numerical dependencies. Inspect the original runner and budget before initiating a new experiment. `python -m phase5.run` sends paid requests. Follow with `python -m phase5.score` using that run's own predictions and traces. Changes to the provider, time, cache and embedding platform can change results and costs. The public offline check and the original trace-level scorer answer different reproducibility questions.

## Restore original private records

The owner's Phase 6 PJ2 workspace contains the original Phase 4 database and application traces, Phase 5 raw responses, cost events, evidence packets and original manifests. Phase 1–3 history is protected by a checksum manifest and archive. These may contain document text, model requests or private local metadata. The public checkout has source, scored records, aggregate audits and links to the source datasets. Exact historical trace replay and the raw ledger audit require authorized access to the original PJ2 files.

For a local replay or offline full recomputation, restore those artifacts in their original paths in a private copy of PJ2. The Phase 6 command `python -m research_delivery.verify` in that workspace checks the historic archive and rebuilds derived results offline. Application SQLite files, historical model requests and full-text evidence are kept with that private workspace.
