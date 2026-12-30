import json
import sys
from pathlib import Path

from policylens.embed import top_k
from policylens.golden import load_golden
from policylens.metrics import hit_at_k, mrr, rank_of, ranked_pages
from policylens.search import embed_with_retry, load_vectors

NAME = "health-companion-policy-wording"
METHODS = {
    "page": Path(f"data/processed/{NAME}.jsonl"),
    "chunk": Path(f"data/chunks/{NAME}.jsonl"),
}

def main() -> None:
    questions = [q for q in load_golden() if q.source_doc == f"{NAME}.pdf" and q.source_page]
    if not questions:
        sys.exit("No golden questions with a source page for this document.")
    query_vectors = embed_with_retry([q.question for q in questions], "RETRIEVAL_QUERY")

    for method, path in METHODS.items():
        lines = path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line]
        vectors = load_vectors([r["text"] for r in records], path.with_suffix(".vectors.json"))
        ranks = []
        for question, query in zip(questions, query_vectors):
            order = [index for index, _ in top_k(query, vectors, k=len(vectors))]
            pages = ranked_pages(order, records)
            rank = rank_of(question.source_page, pages)
            ranks.append(rank)
            if rank is None or rank > 3:
                print(f"  miss {question.id}: wanted page {question.source_page}, got {pages[:3]}")
        print(
            f"{method:5}  n={len(ranks)}  hit@1={hit_at_k(ranks, 1):.2f}  "
            f"hit@3={hit_at_k(ranks, 3):.2f}  hit@5={hit_at_k(ranks, 5):.2f}  MRR={mrr(ranks):.2f}"
        )

if __name__ == "__main__":
    main()