from google.genai import errors

from policylens.search import embed_with_retry, load_vectors

def fake_embed_recording(calls):
    def embed(texts, task_type):
        calls.append(len(texts))
        return [[float(len(t))] for t in texts]

    return embed

def test_texts_are_embedded_in_batches(tmp_path):
    calls = []
    vectors = load_vectors(["a"] * 120, tmp_path / "v.json", embed=fake_embed_recording(calls))
    assert calls == [50, 50, 20]
    assert len(vectors) == 120

def test_saved_vectors_are_reused(tmp_path):
    calls = []
    embed = fake_embed_recording(calls)
    load_vectors(["a", "bb"], tmp_path / "v.json", embed=embed)
    load_vectors(["a", "bb"], tmp_path / "v.json", embed=embed)
    assert calls == [2]

def test_changed_text_is_embedded_again(tmp_path):
    calls = []
    embed = fake_embed_recording(calls)
    load_vectors(["a"], tmp_path / "v.json", embed=embed)
    assert load_vectors(["abc"], tmp_path / "v.json", embed=embed) == [[3.0]]
    assert calls == [1, 1]

def test_rate_limit_is_retried():
    attempts = []

    def embed(texts, task_type):
        attempts.append(1)
        if len(attempts) == 1:
            raise errors.ClientError(429, {"error": {"message": "slow down"}})
        return [[1.0]]

    assert embed_with_retry(["a"], "RETRIEVAL_QUERY", embed=embed, wait=lambda s: None) == [[1.0]]
    assert len(attempts) == 2