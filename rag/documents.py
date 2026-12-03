from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@dataclass(frozen=True)
class DocumentPage:
    source: str
    page: int | None
    text: str


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int | None
    number: int
    text: str


def load_documents(directory: Path) -> tuple[list[DocumentPage], list[str]]:
    if not directory.is_dir():
        raise ValueError(f"Document directory does not exist: {directory}")

    paths = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    pages: list[DocumentPage] = []
    warnings: list[str] = []
    for path in paths:
        source = path.relative_to(directory).as_posix()
        try:
            if path.suffix.lower() == ".pdf":
                reader = PdfReader(path)
                if reader.is_encrypted and not reader.decrypt(""):
                    raise ValueError("PDF is encrypted")
                for page_number, page in enumerate(reader.pages, start=1):
                    text = page.extract_text() or ""
                    if text.strip():
                        pages.append(DocumentPage(source, page_number, text))
                    else:
                        warnings.append(f"{source}, page {page_number}: no text extracted")
            else:
                text = path.read_text(encoding="utf-8-sig")
                if text.strip():
                    pages.append(DocumentPage(source, None, text))
                else:
                    warnings.append(f"{source}: file is empty")
        except Exception as error:
            raise ValueError(f"Could not read {source}: {error}") from error

    if not pages:
        raise ValueError("No readable text found in PDF, TXT, or Markdown documents.")
    return pages, warnings


def chunk_pages(pages: list[DocumentPage], size: int, overlap: int) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be positive and overlap must be between 0 and size - 1.")

    chunks: list[Chunk] = []
    for page in pages:
        words = page.text.split()
        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            chunks.append(Chunk(page.source, page.page, len(chunks), " ".join(words[start:end])))
            if end == len(words):
                break
            start += size - overlap
    return chunks