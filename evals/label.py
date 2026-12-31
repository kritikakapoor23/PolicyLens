import json
import random

from judge_eval import RESULTS, read_rows

from policylens.judge import agreement

SAMPLE_SIZE = 10

def main() -> None:
    rows = read_rows()
    if not rows:
        raise SystemExit("Run evals/judge_eval.py first.")
    for row in random.Random(1).sample(rows, min(SAMPLE_SIZE, len(rows))):
        if row["human_correct"] is not None:
            continue
        print(f"\n{row['id']}: {row['question']}")
        print(f"expected: {row['expected']}\nanswer:   {row['actual']}")
        reply = ""
        while reply not in ("y", "n"):
            reply = input("correct? y/n: ").strip().lower()
        row["human_correct"] = reply == "y"
        RESULTS.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    matching, total = agreement(rows)
    print(f"\nyou and the judge agree on {matching}/{total}")

if __name__ == "__main__":
    main()