"""Build and search the local demo collection. No chat model is used."""

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from ingest import ROOT, load_documents, read_settings, split_documents, split_settings

OWNER = "mudita-meraki-week2"
PROVIDERS = {
    "openai": ("OpenAI", "https://api.openai.com/v1"),
    "openrouter": ("OpenRouter", "https://openrouter.ai/api/v1"),
}
MISSING_INDEX = "No local index found. Run run_ingest.bat before searching."


class RetrievalError(Exception):
    """A message safe to display without exposing credentials or API responses."""


@dataclass(frozen=True)
class Settings:
    directory: Path
    collection: str
    model: str
    k: int
    size: int
    overlap: int
    key: str = field(repr=False)
    provider: str = "openai"

    @property
    def missing_key(self) -> str:
        return f"Missing {self.provider.upper()}_API_KEY. Set it in Windows or your private .env, then restart the app."

    @property
    def provider_name(self) -> str:
        return PROVIDERS[self.provider][0]


def get_settings() -> Settings:
    values = read_settings()
    directory = (values.get("CHROMA_PERSIST_DIRECTORY") or "").strip()
    collection = (values.get("CHROMA_COLLECTION") or "").strip()
    provider = (values.get("EMBEDDING_PROVIDER") or "").strip().lower()
    if provider not in PROVIDERS:
        raise RetrievalError("Set EMBEDDING_PROVIDER to openrouter or openai in .env.")
    model = (values.get(f"{provider.upper()}_EMBEDDING_MODEL") or "").strip()
    if not (directory and collection and model):
        raise RetrievalError("Set the Chroma folder, collection and embedding model in .env.")
    try:
        k = int(values.get("RETRIEVAL_K") or 0)
        if k < 1:
            raise ValueError
    except ValueError:
        raise RetrievalError("Set RETRIEVAL_K to a positive whole number in .env.") from None
    key_name = f"{provider.upper()}_API_KEY"
    key = (os.getenv(key_name) or values.get(key_name) or "").strip()
    if key and (provider == "openrouter") != key.startswith("sk-or-"):
        raise RetrievalError(f"Check {key_name}. Use a key issued by {PROVIDERS[provider][0]}.")
    size, overlap = split_settings()
    return Settings((ROOT / directory).resolve(), collection, model, k, size, overlap, key, provider)


def demo_chunks(settings: Settings) -> list[Document]:
    return split_documents(load_documents(), settings.size, settings.overlap)


def index_metadata(settings: Settings, chunks: list[Document]) -> dict:
    # Include the source fields so even a manifest-only change invalidates the index.
    payload = [(doc.page_content, doc.metadata) for doc in chunks]
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return {
        "owner": OWNER,
        "embedding_provider": settings.provider,
        "embedding_model": settings.model,
        "chunk_size": settings.size,
        "chunk_overlap": settings.overlap,
        "chunk_count": len(chunks),
        "source_digest": fingerprint,
    }


def embeddings(settings: Settings):
    from langchain_openai import OpenAIEmbeddings

    if not settings.key:
        raise RetrievalError(settings.missing_key)
    # The short demo passages can be sent directly, without downloading a tokenizer.
    return OpenAIEmbeddings(
        api_key=settings.key, model=settings.model, check_embedding_ctx_length=False,
        base_url=PROVIDERS[settings.provider][1], model_kwargs={"encoding_format": "float"},
        timeout=30, max_retries=1,
    )


def local_client(settings: Settings):
    import chromadb

    return chromadb.PersistentClient(
        path=str(settings.directory),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )


def existing_collection(client, settings: Settings):
    from chromadb.errors import NotFoundError

    try:
        collection = client.get_collection(settings.collection, embedding_function=None)
    except NotFoundError:
        return None
    if (collection.metadata or {}).get("owner") != OWNER:
        raise RetrievalError("This collection belongs to another project. Choose a new CHROMA_COLLECTION.")
    return collection


def index_problem(collection, expected: dict) -> str:
    if collection is None:
        return MISSING_INDEX
    if collection.metadata.get("embedding_provider") != expected["embedding_provider"]:
        return "The embedding provider changed. Run run_ingest.bat to rebuild the index."
    if collection.metadata.get("embedding_model") != expected["embedding_model"]:
        return "The embedding model differs from the saved index. Run run_ingest.bat to rebuild it."
    if collection.metadata != expected or collection.count() != expected["chunk_count"]:
        return "Sources or splitting settings changed, or the index is incomplete. Run run_ingest.bat to rebuild it."
    return ""


def saved_index_problem(settings: Settings, expected: dict) -> str:
    """A failed first ingestion can leave a database file without a collection."""
    if not (settings.directory / "chroma.sqlite3").is_file():
        return MISSING_INDEX
    with local_client(settings) as client:
        return index_problem(existing_collection(client, settings), expected)


def build_index(settings: Settings) -> str:
    if not settings.key:
        raise RetrievalError(settings.missing_key)
    chunks = demo_chunks(settings)
    expected = index_metadata(settings, chunks)
    texts = [doc.page_content for doc in chunks]
    ids = [doc.metadata["chunk_id"] for doc in chunks]
    with local_client(settings) as client:
        existing = existing_collection(client, settings)
        if not index_problem(existing, expected):
            return f"Index unchanged. Reused {len(chunks)} chunks without an embedding request."

        # Finish the remote request before touching the previous collection.
        vectors = embeddings(settings).embed_documents(texts)
        if len(vectors) != len(chunks) or not all(vectors):
            raise RetrievalError("Incomplete embedding response. The previous index was left in place.")
        if existing is not None:
            client.delete_collection(settings.collection)
        collection = client.create_collection(
            name=settings.collection, embedding_function=None, metadata=expected,
        )
        collection.upsert(
            ids=ids, documents=texts, metadatas=[doc.metadata for doc in chunks], embeddings=vectors,
        )
        if index_problem(collection, expected):
            raise RetrievalError("The local index is incomplete. Run run_ingest.bat again.")
    return f"Indexed {len(chunks)} chunks in {settings.collection} using {settings.model} via {settings.provider_name}."


def search(settings: Settings, question: str) -> list[tuple[Document, float]]:
    if not question.strip():
        raise RetrievalError("Enter a question before searching.")
    if not settings.key:
        raise RetrievalError(settings.missing_key)
    if not (settings.directory / "chroma.sqlite3").is_file():
        raise RetrievalError(MISSING_INDEX)

    from langchain_chroma import Chroma

    expected = index_metadata(settings, demo_chunks(settings))
    with local_client(settings) as client:
        problem = index_problem(existing_collection(client, settings), expected)
        if problem:
            raise RetrievalError(problem)
        store = Chroma(
            client=client, collection_name=settings.collection,
            embedding_function=embeddings(settings), create_collection_if_not_exists=False,
        )
        return store.similarity_search_with_score(
            question.strip(), k=min(settings.k, expected["chunk_count"])
        )


def safe_message(error: Exception) -> str:
    # Raw SDK errors can contain sensitive request details.
    if isinstance(error, RetrievalError):
        return str(error)
    if getattr(error, "status_code", None) == 402:
        return "Check the selected provider's credits and the spending limit on this API key."
    if type(error).__name__ == "RateLimitError":
        code = getattr(error, "code", None)
        if code == "credit_balance_exhausted":
            return (
                "The OpenAI API organization is out of credits. Check its balance at "
                "https://platform.openai.com/settings/organization/billing/overview "
                "and retry when credits are available."
            )
        if code == "insufficient_quota" or getattr(error, "type", None) == "insufficient_quota":
            return (
                "OpenAI reported insufficient_quota. Check the API organization's "
                "credit balance and spending limits, then retry."
            )
        if code == "rate_limit_exceeded":
            return "OpenAI reported a temporary rate limit. Wait a minute and retry."
    messages = {
        "AuthenticationError": "The provider rejected the API key. Check the selected provider and key.",
        "RateLimitError": "Check your API credits and rate limits, then retry.",
        "APIConnectionError": "Could not reach the provider. Check your connection and retry.",
        "APITimeoutError": "The model request timed out. Please retry.",
        "BadRequestError": "Check the selected model, input length and token limit, then retry.",
        "NotFoundError": "Check that the selected model and endpoint are available to your API project.",
    }
    return messages.get(
        type(error).__name__,
        f"Operation failed ({type(error).__name__}). Check .env, the source files and local Chroma folder.",
    )


if __name__ == "__main__":
    try:
        config = get_settings()
        print(f"Embedding provider: {config.provider_name}", flush=True)
        print(build_index(config))
    except Exception as error:
        raise SystemExit(safe_message(error)) from None
