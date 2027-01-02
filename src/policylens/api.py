"""HTTP API for PolicyLens."""

import logging
import os
import secrets
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from google.genai import errors
from pydantic import BaseModel, Field

from policylens import answer
from policylens.embed import embed_texts
from policylens.llm import LLMError

# A web request must not sit through minutes of retries.
answer.MAX_ATTEMPTS = 2
answer.WAIT_SECONDS = 2


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def require_key(x_api_key: str = Header(default="")) -> None:
    expected = os.environ.get("POLICYLENS_API_KEY")
    if expected and not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "missing or wrong API key")


def create_app(load_index=answer.load_index, embed=embed_texts, generate=answer.call_model):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.index = load_index()
        yield

    app = FastAPI(title="PolicyLens", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ask", dependencies=[Depends(require_key)])
    def ask(body: Question) -> answer.Answer:
        chunks, vectors = app.state.index
        try:
            query = embed([body.question], "RETRIEVAL_QUERY")[0]
            return answer.answer_question(
                body.question, query, chunks, vectors, generate=generate
            )
        except (LLMError, errors.APIError) as exc:
            logging.getLogger("policylens").warning("model call failed: %s", exc)
            raise HTTPException(503, "The model is unavailable. Try again shortly.") from exc

    return app


app = create_app()