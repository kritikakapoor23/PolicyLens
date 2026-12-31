import json
from pathlib import Path

from policylens.answer import answer_question, load_index
from policylens.golden import load_golden
from policylens.judge import judge
from policylens.search import DOC, embed_with_retry

RESULTS = Path(f"evals/results/judged_{DOC}.jsonl")

def read_rows() -> list[dict]:
    if not RESULTS.exists():
        return []
    return [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line]

def main() -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in read_rows()}
    questions = [q for q in load_golden() if q.kind != "unanswerable"]
    chunks, vectors = load_index()
    for question in questions:
        if question.id in done:
            continue
        query = embed_with_retry([question.question], "RETRIEVAL_QUERY")[0]
        answer = answer_question(question.question, query, chunks, vectors)
        verdict = judge(question.question, question.expected_answer, answer.answer)
        row = {
            "id": question.id,
            "question": question.question,
            "expected": question.expected_answer,
            "actual": answer.answer,
            "judge_correct": verdict.correct,
            "reason": verdict.reason,
            "human_correct": None,
        }
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(question.id, "correct" if verdict.correct else f"WRONG: {verdict.reason}", flush=True)
    rows = read_rows()
    print(f"judge says correct: {sum(r['judge_correct'] for r in rows)}/{len(rows)}")

if __name__ == "__main__":
    main()