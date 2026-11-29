"""Extract text from policy PDFs, one record per page."""

from pathlib import Path

import pymupdf

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")


def extract_pages(pdf_path: Path) -> list[dict]:
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            pages.append({"page": page.number + 1, "text": page.get_text()})
    return pages


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pdf in sorted(RAW_DIR.glob("*.pdf")):
        pages = extract_pages(pdf)
        # TODO 2: write one JSON line per page to OUT_DIR / f"{pdf.stem}.jsonl"
        #         each record: {"doc": pdf.name, "page": ..., "text": ...}
        # TODO 3: print the document name, its page count, and how many pages have
        #         NO text (a page with no text is probably a scanned image)


if __name__ == "__main__":
    main()
