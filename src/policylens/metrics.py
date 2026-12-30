def ranked_pages(ranked_indexes: list[int], records: list[dict]) -> list[int]:
    pages: list[int] = []
    for index in ranked_indexes:
        page = records[index]["page"]
        if page not in pages:
            pages.append(page)
    return pages


def rank_of(page: int, pages: list[int]) -> int | None:
    return pages.index(page) + 1 if page in pages else None


def hit_at_k(ranks: list[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r is not None) / len(ranks)