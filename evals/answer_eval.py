from policylens.answer import answer_question, load_index
from policylens.golden import load_golden
from policylens.search import embed_with_retry

def main() -> None:
    questions = load_golden()
    chunks, vectors = load_index()
    queries = embed_with_retry([q.question for q in questions], "RETRIEVAL_QUERY")
    cited, refused = [], []
    for question, query in zip(questions, queries):
        result = answer_question(question.question, query, chunks, vectors)
        if question.kind == "unanswerable":
            correct = not result.found
            refused.append(correct)
        else:
            correct = question.source_page in result.pages
            cited.append(correct)
        if not correct:
            print(f"  miss {question.id}: pages {result.pages}: {result.answer}")
        print(f"{question.id} done", flush=True)
    print(f"cited the expected page: {sum(cited)}/{len(cited)}")
    print(f"refused unanswerable:    {sum(refused)}/{len(refused)}")

if __name__ == "__main__":
    main()