"""Document parsing (PDF/TXT), cleaning and chunking."""
from io import BytesIO
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.logging import get_logger
from app.core.text import clean_text

log = get_logger("ingestion")

SUPPORTED_TYPES = {".pdf": "pdf", ".txt": "txt", ".md": "txt"}


class IngestionError(ValueError):
    pass


def detect_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_TYPES:
        raise IngestionError(f"Unsupported file type '{ext}'. Upload PDF or TXT files.")
    return SUPPORTED_TYPES[ext]


def extract_text(filename: str, data: bytes) -> str:
    """Return cleaned plain text from a PDF or text file."""
    file_type = detect_type(filename)
    if not data:
        raise IngestionError("File is empty.")
    if file_type == "pdf":
        try:
            reader = PdfReader(BytesIO(data))
            pages = [(p.extract_text() or "") for p in reader.pages]
        except Exception as exc:  # pypdf raises many exception types
            raise IngestionError(f"Could not parse PDF: {exc}") from exc
        raw = "\n\n".join(pages)
    else:
        try:
            raw = data.decode("utf-8")
        except UnicodeDecodeError:
            raw = data.decode("latin-1")
    text = clean_text(raw)
    if len(text) < 20:
        raise IngestionError("No extractable text found (scanned PDFs without OCR are not supported).")
    return text


def chunk_text(text: str, chunk_size: int = 600, chunk_overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph and sentence boundaries."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        keep_separator="end",
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]
