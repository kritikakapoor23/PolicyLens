from policylens.metrics import hit_at_k, mrr, rank_of, ranked_pages

def test_chunks_from_one_page_count_once():
    records = [{"page": 4}, {"page": 13}, {"page": 13}]
    assert ranked_pages([1, 2, 0], records) == [13, 4]

def test_rank_starts_at_one_and_can_be_missing():
    assert rank_of(13, [13, 4]) == 1
    assert rank_of(9, [13, 4]) is None

def test_hit_at_k_counts_misses():
    assert hit_at_k([1, 3, None, 5], 3) == 0.5

def test_mrr_averages_reciprocal_ranks():
    assert mrr([1, 2, None]) == 0.5