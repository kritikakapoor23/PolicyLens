"""Embeddings and cosine similarity, by hand."""

import math

from google.genai import types

from policylens.llm import _get_client

EMBED_MODEL = "gemini-embedding-001"
DIMENSIONS = 768


def embed_texts(texts: list[str], task_type: str) -> list[list[float]]:
    client = _get_client()
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type, output_dimensionality=DIMENSIONS
        ),
    )
    return [e.values for e in response.embeddings]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x**2 for x in a))
    length_b = math.sqrt(sum(y**2 for y in b))
    return dot / (length_a * length_b)


def top_k(
    query_vec: list[float], doc_vecs: list[list[float]], k: int = 3
) -> list[tuple[int, float]]:
    scored = [(i, cosine(query_vec, v)) for i, v in enumerate(doc_vecs)]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]


def main() -> None:
    import json
    import sys
    from pathlib import Path

    question = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "What is the waiting period for pre-existing diseases?"
    )
    path = Path("data/processed/health-companion-policy-wording.jsonl")
    pages = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    texts = [p["text"] for p in pages]
    doc_vecs = embed_texts(texts, "RETRIEVAL_DOCUMENT")
    query_vec = embed_texts([question], "RETRIEVAL_QUERY")[0]
    for i, score in top_k(query_vec, doc_vecs, k=3):
        print(
            pages[i]["page"], round(score, 3), pages[i]["text"][:100].replace("\n", " ")
        )


if __name__ == "__main__":
    main()
