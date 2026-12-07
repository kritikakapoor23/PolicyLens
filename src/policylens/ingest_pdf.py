"""Extract text from policy PDFs, one record per page."""

import json
import unicodedata
from pathlib import Path

import pymupdf

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")


def extract_pages(pdf_path: Path) -> list[dict]:
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            pages.append(
                {
                    "page": page.number + 1,
                    "text": unicodedata.normalize("NFKC", page.get_text()),
                }
            )
    return pages


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pdf in sorted(RAW_DIR.glob("*.pdf")):
        pages = extract_pages(pdf)
        out_path = OUT_DIR / f"{pdf.stem}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for p in pages:
                record = {"doc": pdf.name, "page": p["page"], "text": p["text"]}
                f.write(json.dumps(record) + "\n")
        empty = sum(1 for p in pages if not p["text"].strip())
        print(f"{pdf.name}: {len(pages)} pages, {empty} empty")


if __name__ == "__main__":
    main()
