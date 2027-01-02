# Results

Measured numbers only. One row per measurement; "Runs" says how many samples it comes from.

| Date | What | Model | Model calls | Tokens (in / out) | Total time | Cost | Runs |
|---|---|---|---|---|---|---|---|
| 2026-10-31 | LangChain agent, 1 co-payment question | gemini-3.5-flash-lite | 3 (+2 tool calls) | 600 / 127 | 40.8 s | $0.000498 | 1 |

## Retrieval

| Date | Method | Questions | Result | Notes |
|---|---|---|---|---|
| (today's date) | Page-level embeddings (gemini-embedding-001, 768 dims) | 1 | correct page ranked 1st (score 0.765) | very small sample; golden set still to be written |

| 2026-12-29 | Chunk-level embeddings (1000 chars, 200 overlap) | 1 | correct page ranked 1st (score 0.793) | top 3 chunks all from the answer page |
| 2026-12-30 | Page-level embeddings | 26 | hit@1 0.77, hit@3 0.96, MRR 0.87 | Health Companion, AI-drafted questions |
| 2026-12-30 | Chunk-level embeddings | 26 | hit@1 0.88, hit@3 1.00, MRR 0.94 | same questions |

## Answers

| Date | Questions | Expected page cited | Unanswerable refused | Notes |
|---|---|---|---|---|
| 2026-12-31 | 30 | 26/26 as first labelled, 27/27 after relabel | 3/4, then 3/3 | q029 relabelled: the policy points to a benefits table. Answer wording not yet checked |
| Version | Judge-graded correct | Note |
|---|---|---|
| Plain chunks | 26/27 | said maternity is covered |
| Section labels | 26/27 | maternity fixed; one amount question gave no figure |
| Calculation instruction | 27/27 | tuned after seeing these questions |

Limits: one 30-page document, AI-drafted questions, judge uses the same model and is not yet checked against human grading.
| 2027-01-01 | Page-level, 109-page held-out policy | 22 | hit@1 0.55, hit@3 0.86, MRR 0.71 | nothing tuned on this document |
| 2027-01-01 | Chunk-level, 109-page held-out policy | 22 | hit@1 0.68, hit@3 0.91, MRR 0.79 | section labels not adapted to it |
| Held-out, 109 pages, after 3 fixes | 20/22 expected page cited, 3/3 refused | tuned on these misses; p001 answers the wrong question, p011 states Rs 10,00,000 instead of Rs 1,00,000 |