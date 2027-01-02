import json

import pytest

from policylens.answer import NOT_FOUND, answer_question, with_previous
from policylens.llm import LLMError

CHUNKS = [{"page": 13, "text": "36 months"}, {"page": 4, "text": "definition"}]
VECTORS = [[1.0, 0.0], [0.9, 0.1]]

def ask(reply):
    return answer_question("q", [1.0, 0.0], CHUNKS, VECTORS, generate=lambda prompt: reply)

def reply(found, pages, answer="36 months"):
    return json.dumps({"found": found, "answer": answer, "pages": pages})

def test_answer_keeps_its_citation():
    result = ask(reply(True, [13]))
    assert (result.found, result.pages) == (True, [13])

def test_invented_page_is_removed():
    assert ask(reply(True, [13, 99])).pages == [13]

def test_answer_without_a_real_citation_is_rejected():
    assert ask(reply(True, [99])).answer == NOT_FOUND

def test_not_found_has_no_pages():
    result = ask(reply(False, [13], answer="guess"))
    assert (result.answer, result.pages) == (NOT_FOUND, [])

def test_broken_json_raises():
    with pytest.raises(LLMError):
        ask("not json")

def test_prompt_contains_passages_and_question():
    seen = []

    def generate(prompt):
        seen.append(prompt)
        return reply(True, [13])

    answer_question("How long?", [1.0, 0.0], CHUNKS, VECTORS, generate=generate)
    assert "[page 13]" in seen[0] and "How long?" in seen[0]

def test_the_chunk_before_a_hit_on_the_same_page_is_included():
    chunks = [{"page": 44, "text": "a"}, {"page": 45, "text": "rule"}, {"page": 45, "text": "list"}]
    assert with_previous([2, 0], chunks) == [1, 2, 0]
    assert with_previous([2, 1], chunks) == [1, 2]