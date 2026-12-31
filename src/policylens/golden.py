import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

GOLDEN_PATH = Path(os.environ.get("POLICYLENS_GOLDEN", "evals/golden.jsonl"))

class GoldenQuestion(BaseModel):
    id: str
    question: str = Field(min_length=5)
    expected_answer: str
    source_doc: str | None = None
    source_page: int | None = Field(default=None, ge=1)
    kind: Literal["answerable", "numeric", "unanswerable"]

def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenQuestion]:
    questions = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(GoldenQuestion.model_validate_json(line))
    return questions