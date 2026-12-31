import pytest
from policylens.chunk import chunk_pages, split_text

TEXT = " ".join(f"word{i}" for i in range(200))

def test_short_text_is_one_chunk():
    assert split_text("a short clause") == ["a short clause"]

def test_empty_text_gives_no_chunks():
    assert split_text("   ") == []

def test_chunks_respect_the_size_limit():
    assert all(len(c) <= 100 for c in split_text(TEXT, size=100, overlap=20))

def test_neighbouring_chunks_overlap():
    chunks = split_text(TEXT, size=100, overlap=20)
    for left, right in zip(chunks, chunks[1:]):
        assert right.split()[0] in left.split()

def test_no_words_are_lost():
    chunks = split_text(TEXT, size=100, overlap=20)
    assert {w for c in chunks for w in c.split()} == set(TEXT.split())

def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text(TEXT, size=50, overlap=50)

def test_chunks_keep_their_page_number():
    records = chunk_pages([{"doc": "d.pdf", "page": 7, "text": "a clause"}])
    assert records == [{"id": "d.pdf-p7-c1", "doc": "d.pdf", "page": 7, "text": "a clause"}]

def test_section_heading_carries_to_later_pages():
    pages = [
        {"doc": "d.pdf", "page": 13, "text": "Standard Exclusions follow"},
        {"doc": "d.pdf", "page": 15, "text": "Maternity expenses"},
    ]
    assert chunk_pages(pages)[1]["text"] == "[Section: Exclusions (NOT covered)] Maternity expenses"


def test_section_does_not_carry_to_another_document():
    pages = [
        {"doc": "a.pdf", "page": 1, "text": "Standard Exclusions"},
        {"doc": "b.pdf", "page": 1, "text": "Maternity"},
    ]
    assert chunk_pages(pages)[1]["text"] == "Maternity"