from policylens.judge import Verdict, agreement, judge

def test_judge_sends_all_three_texts_and_reads_the_verdict():
    seen = []

    def generate(prompt, schema, label):
        seen.extend([prompt, schema, label])
        return '{"correct": false, "reason": "wrong number"}'

    verdict = judge("How long?", "36 months", "24 months", generate=generate)
    assert verdict.correct is False
    assert all(text in seen[0] for text in ("How long?", "36 months", "24 months"))
    assert seen[1:] == [Verdict, "judge"]


def test_agreement_ignores_unlabelled_rows():
    rows = [
        {"judge_correct": True, "human_correct": True},
        {"judge_correct": True, "human_correct": False},
        {"judge_correct": False, "human_correct": None},
    ]
    assert agreement(rows) == (1, 2)