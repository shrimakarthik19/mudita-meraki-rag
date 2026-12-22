"""Prepare the six demo sources in memory, without an index or model."""

import csv
from pathlib import Path

from dotenv import dotenv_values
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent
# A manifest edit must never redirect the loader to another folder or file.
SOURCE_FILES = (
    "01_product_catalogue.md",
    "02_fragrance_guide.md",
    "03_candle_care.md",
    "04_shipping_policy.md",
    "05_returns_policy.md",
    "06_faq_and_escalation.md",
)
FIELDS = ("doc_id", "source_file", "title", "version", "effective_date", "doc_type", "data_kind")


def read_settings(root: Path = ROOT) -> dict:
    """Read defaults and local settings without expanding other environment variables."""
    settings = dotenv_values(root / ".env.example", interpolate=False)
    settings.pop("OPENAI_API_KEY", None)
    settings.pop("OPENROUTER_API_KEY", None)
    if (root / ".env").is_file():
        settings.update(dotenv_values(root / ".env", encoding="utf-8-sig", interpolate=False))
    return settings


def split_settings(root: Path = ROOT) -> tuple[int, int]:
    """Use only the two character counts from the template or local overrides."""
    settings = read_settings(root)
    try:
        size = int(settings["CHUNK_SIZE"])
        overlap = int(settings["CHUNK_OVERLAP"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("Set CHUNK_SIZE and CHUNK_OVERLAP to whole numbers.") from None
    if not 0 <= overlap < size:
        raise ValueError("Use a positive chunk size and an overlap from zero to below the size.")
    return size, overlap


def load_documents(root: Path = ROOT) -> list[Document]:
    """Check the entire manifest before opening any source text."""
    sources = {}
    ids = set()
    with (root / "data" / "source_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            metadata = {field: (row.get(field) or "").strip() for field in FIELDS}
            for field, value in metadata.items():
                if not value:
                    raise ValueError(f"Manifest row {line} is missing {field}.")
            doc_id = metadata["doc_id"]
            filename = metadata["source_file"]
            if doc_id in ids:
                raise ValueError(f"Duplicate source ID on manifest row {line}: {doc_id}.")
            if filename not in SOURCE_FILES or filename in sources:
                raise ValueError(f"Unexpected or repeated source_file on manifest row {line}.")
            ids.add(doc_id)
            sources[filename] = metadata

    missing = set(SOURCE_FILES) - sources.keys()
    if missing:
        raise ValueError("Missing from the manifest: " + ", ".join(sorted(missing)))

    documents = []
    folder = root / "knowledge"
    for filename in SOURCE_FILES:
        path = folder / filename
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Expected a local file at knowledge/{filename}.")
        text = path.read_text(encoding="utf-8-sig")
        metadata = sources[filename]
        if f"Source ID: {metadata['doc_id']}" not in text.splitlines():
            raise ValueError(f"Missing or mismatched source ID in {filename}.")
        documents.append(Document(page_content=text, metadata=metadata))
    return documents


def split_documents(documents: list[Document], size: int, overlap: int) -> list[Document]:
    """Keep each passage linked to its source and its position in that text."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, add_start_index=True
    )
    chunks = []
    for document in documents:
        for number, chunk in enumerate(splitter.split_documents([document]), start=1):
            chunk.metadata["chunk_id"] = f"{document.metadata['doc_id']}-{number:03d}"
            chunks.append(chunk)
    return chunks
