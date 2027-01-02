"""Split extracted pages into overlapping chunks that keep their page and section."""

import json
import re
from pathlib import Path

IN_DIR = Path("data/processed")
OUT_DIR = Path("data/chunks")
CHUNK_CHARS = 1000
OVERLAP_CHARS = 200
# Headings used by this insurer's policy wordings.
SECTIONS = {
    "Standard Definitions": "Definitions",
    "Specific Definitions": "Definitions",
    "Benefits covered under the Policy": "Benefits (covered)",
    "Standard Exclusions": "Exclusions (NOT covered)",
    "Specific Exclusions": "Exclusions (NOT covered)",
    "General Terms and Clauses": "General terms",
}
# Numbered headings, such as "4.2 Critical Illness Cover What is covered".
BENEFIT = r"\b[34]\.\d{1,2} (?P<benefit>[A-Z][^:.]{2,60}?) What is covered"
NUMBERED_EXCLUSIONS = r"(?P<excluded>\b5\.[12] (?:Standard|Specific) exclusions)"
HEADING = re.compile("|".join([BENEFIT, NUMBERED_EXCLUSIONS, *SECTIONS]))


def section_name(match: re.Match) -> str:
    if match["benefit"]:
        return match["benefit"]
    if match["excluded"]:
        return "Exclusions (NOT covered)"
    return SECTIONS[match[0]]


def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Split on word boundaries; each chunk starts with the tail of the previous one."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[str] = []
    current: list[str] = []
    length = 0  # characters in current, counting one space after each word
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
    """Return the chunk prefixed with its section, and the section in force after it."""
    found = [section_name(match) for match in HEADING.finditer(text)]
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