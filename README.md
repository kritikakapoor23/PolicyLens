# PolicyLens

Cited question answering over health-insurance policy documents.

## Why this exists

Insurance policies are long PDFs full of conditions: waiting periods, exclusions, sub-limits, co-payments. A plain chatbot doesn't know a specific policy, makes things up, and can't show where an answer came from. PolicyLens answers from the documents only and shows its source.

## How it will work

1. **Retrieve:** find the passages in the policy documents most relevant to the question.
2. **Answer:** give the model only those passages and ask it to answer from them.
3. **Cite:** return the answer with the page and clause it came from, and say "not found" when the documents don't answer it.

## Built so far

- Project setup with pinned dependencies (Python 3.12, `uv`)
- Streaming LLM wrapper: timing, token counts, retries, clean errors (`src/policylens/llm.py`)
- Hand-written tool-calling loop with a calculator and a stub policy search (`src/policylens/agent_loop.py`)
- Structured extraction with Pydantic validation and retry on invalid output (`src/policylens/structured.py`)
- Temperature experiment: on a clear snippet, extraction gave identical output across 5 runs at temperature 0.0 and 1.0 (`evals/temperature_experiment.py`)
- The same tool loop rebuilt with LangChain `create_agent`, with middleware that returns tool errors to the model instead of crashing (`src/policylens/agent_lc.py`)
- Local cost and latency log: one JSON line per model call, plus a summary and unit tests (`src/policylens/cost_log.py`)
- Optional Langfuse tracing for the LangChain agent, plus a local cost and latency log (`src/policylens/cost_log.py`)
- Page-by-page PDF text extraction for two policy wordings (139 pages) and a validated schema for the golden question set (`src/policylens/ingest_pdf.py`, `golden.py`)
- Embeddings, cosine similarity and page-level semantic search over a policy document, with unicode cleaning during PDF extraction (`src/policylens/embed.py`)
- Overlapping text chunks that keep their page number, with unit tests (`src/policylens/chunk.py`)
- Semantic search over chunks, with saved vectors, batching and rate-limit retry (`src/policylens/search.py`)
- Retrieval evaluation comparing page and chunk search with hit@k and MRR (`evals/retrieval_eval.py`)
- 30-question golden set; chunking raised hit@1 from 0.77 to 0.88 on 26 answerable questions (one policy document)
- Cited answers from retrieved chunks, with page numbers and "not found" when the policy doesn't say (`src/policylens/answer.py`)
- Answer grading found an exclusion reported as cover; labelling chunks with their section fixed it (27/27 judge-graded on a tuned 30-page test set)
- HTTP API (`POST /ask`) with input validation, an optional API key and safe error messages (`src/policylens/api.py`)

## Next

Deploy the API.

## Planned

- Document ingestion and search (retrieval) to replace the stub policy search
- An evaluation set measuring retrieval accuracy, answer faithfulness, cost and latency
- The policy search and calculators exposed as MCP servers (Model Context Protocol), so any compatible agent can use them
Load real policy documents and search them, replacing the stub policy search.

## Run it

Needs a Gemini API key in the `GEMINI_API_KEY` environment variable. Never commit it.

```bash
uv sync
uv run python -m policylens.llm
uv run python -m policylens.agent_loop
uv run python -m policylens.structured
uv run python evals/temperature_experiment.py
uv run python -m policylens.agent_lc
uv run python -m policylens.cost_log
uv run pytest
uv run uvicorn policylens.api:app --port 8000
```