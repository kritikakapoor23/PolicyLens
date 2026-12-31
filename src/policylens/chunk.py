import json
import re
from pathlib import Path

IN_DIR = Path("data/processed")
OUT_DIR = Path("data/chunks")
CHUNK_CHARS = 1000
OVERLAP_CHARS = 200
SECTIONS = {
    "Standard Definitions": "Definitions",
    "Specific Definitions": "Definitions",
    "Benefits covered under the Policy": "Benefits (covered)",
    "Standard Exclusions": "Exclusions (NOT covered)",
    "Specific Exclusions": "Exclusions (NOT covered)",
    "General Terms and Clauses": "General terms",
}
HEADING = re.compile("|".join(SECTIONS))

def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[str] = []
    current: list[str] = []
    length = 0 
    for word in text.split():
        if current and length + len(word) > size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            tail_length = 0
            for previous in reversed(current):
                if tail_length + len(previous) + 1 > overlap:
                    break
                tail.insert(0, previous)
                tail_length += len(previous) + 1
            current, length = tail, tail_length
        current.append(word)
        length += len(word) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks

def label_section(text: str, section: str) -> tuple[str, str]:
    found = [SECTIONS[heading] for heading in HEADING.findall(text)]
    names = list(dict.fromkeys(name for name in [section, *found] if name))
    if names:
        text = f"[Section: {' then '.join(names)}] {text}"
    return text, found[-1] if found else section

def chunk_pages(pages: list[dict]) -> list[dict]:
    records = []
    section, doc = "", None
    for page in pages:
        if page["doc"] != doc:
            section, doc = "", page["doc"]
        for number, piece in enumerate(split_text(page["text"]), start=1):
            text, section = label_section(piece, section)
            records.append(
                {
                    "id": f"{page['doc']}-p{page['page']}-c{number}",
                    "doc": page["doc"],
                    "page": page["page"],
                    "text": text,
                }
            )
    return records

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(IN_DIR.glob("*.jsonl")):
        lines = path.read_text(encoding="utf-8").splitlines()
        pages = [json.loads(line) for line in lines if line]
        chunks = chunk_pages(pages)
        with (OUT_DIR / path.name).open("w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk) + "\n")
        longest = max((len(c["text"]) for c in chunks), default=0)
        print(f"{path.name}: {len(pages)} pages -> {len(chunks)} chunks, longest {longest} chars")

if __name__ == "__main__":
    main()