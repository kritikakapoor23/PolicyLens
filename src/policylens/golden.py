from pathlib import Path

from pydantic import BaseModel

GOLDEN_PATH = Path("evals/golden.jsonl")


class GoldenQuestion(BaseModel):
    # TODO 4: fields: id (str), question (str, at least 5 characters),
    #         expected_answer (str), source_doc (str or None),
    #         source_page (int >= 1, or None),
    #         kind (Literal: "answerable", "numeric" or "unanswerable")
    ...


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenQuestion]:
    # TODO 5: read the file line by line (skip empty lines) and validate each
    #         line with GoldenQuestion.model_validate_json
    ...
