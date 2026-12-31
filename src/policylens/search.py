import os
import hashlib
import json
import sys
import time
from pathlib import Path
from google.genai import errors
from policylens.embed import DIMENSIONS, EMBED_MODEL, embed_texts, top_k

# search.py
DOC = os.environ.get("POLICYLENS_DOC", "health-companion-policy-wording")
CHUNKS_PATH = Path(f"data/chunks/{DOC}.jsonl")
BATCH_SIZE = 50
MAX_ATTEMPTS = 5
WAIT_SECONDS = 60

def embed_with_retry(texts, task_type, embed=embed_texts, wait=time.sleep):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return embed(texts, task_type)
        except errors.APIError as exc:
            if exc.code not in {429, 500, 503, 504} or attempt == MAX_ATTEMPTS:
                raise
            print(f"error {exc.code}, waiting {WAIT_SECONDS}s", file=sys.stderr)
            wait(WAIT_SECONDS)

def cache_key(texts: list[str]) -> str:
    """Changes whenever the model, the dimensions or any chunk changes."""
    content = json.dumps([EMBED_MODEL, DIMENSIONS, texts])
    return hashlib.sha256(content.encode("utf-8")).hexdigest()

def load_vectors(texts, cache_path: Path, embed=embed_texts, wait=time.sleep):
    key = cache_key(texts)
    vectors = []
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        if saved["key"] == key:
            vectors = saved["vectors"]
    while len(vectors) < len(texts):
        batch = texts[len(vectors) : len(vectors) + BATCH_SIZE]
        vectors += embed_with_retry(batch, "RETRIEVAL_DOCUMENT", embed, wait)
        cache_path.write_text(json.dumps({"key": key, "vectors": vectors}), encoding="utf-8")
        print(f"embedded {len(vectors)}/{len(texts)}", file=sys.stderr)
    return vectors

def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else "What is the co-payment?"
    lines = CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
    chunks = [json.loads(line) for line in lines if line]
    vectors = load_vectors([c["text"] for c in chunks], CHUNKS_PATH.with_suffix(".vectors.json"))
    query = embed_with_retry([question], "RETRIEVAL_QUERY")[0]
    for index, score in top_k(query, vectors, k=5):
        chunk = chunks[index]
        print(f"page {chunk['page']}  {score:.3f}  {chunk['text'][:200]}\n")

if __name__ == "__main__":
    main()