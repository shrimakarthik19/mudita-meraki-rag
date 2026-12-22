"""One LangChain run per user question, shared by Streamlit and the evaluation runner."""

from dataclasses import asdict, dataclass, field

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig, RunnableLambda
from pydantic import PrivateAttr

import rag
import retrieval
from observability import TraceInfo, finish_trace, start_trace, trace_settings


class DemoRetriever(BaseRetriever):
    """Expose the existing Chroma search as a native LangChain retriever."""

    _settings: retrieval.Settings = PrivateAttr()

    def __init__(self, settings):
        super().__init__()
        self._settings = settings

    def _get_relevant_documents(self, query: str) -> list[Document]:
        try:
            matches = retrieval.search(self._settings, query)
        except Exception as error:
            raise retrieval.RetrievalError(retrieval.safe_message(error)) from None
        return [
            Document(page_content=doc.page_content,
                     metadata={**doc.metadata, "rank": rank, "distance": distance})
            for rank, (doc, distance) in enumerate(matches, 1)
        ]


@dataclass
class Result:
    passages: rag.Passages = field(default_factory=list)
    answer: rag.Answer | None = None
    error: str | None = None
    trace: TraceInfo = field(default_factory=TraceInfo)


def run_question(settings, options, question, *, case=None):
    """Pass options=None for retrieval only. Never put settings or keys in run inputs."""
    result = Result()
    question = question.strip()
    if not question:
        result.error = "Enter a question before searching."
        return result
    retriever = DemoRetriever(settings)

    def respond(query: str, config: RunnableConfig):
        docs = retriever.invoke(query, config={**config, "run_name": "Retrieve demo passages"})
        result.passages = [(doc, doc.metadata["distance"]) for doc in docs]
        if options is None:
            return {"chunks": [doc.metadata["chunk_id"] for doc in docs]}
        try:
            result.answer = rag.generate(settings, options, query, result.passages, run_config=config)
        except Exception as error:
            # Preserve retrieved evidence for the UI even if generation fails.
            raise retrieval.RetrievalError(retrieval.safe_message(error)) from None
        return asdict(result.answer)

    name = "Mudita Meraki - Answer" if options else "Mudita Meraki - Search"
    if case:
        name += f" - {case}"
    metadata = {
        "langfuse_trace_name": name,
        "collection": settings.collection, "embedding_model": settings.model,
        "provider": settings.provider_name, "retrieval_k": str(settings.k),
    }
    if options:
        metadata["chat_model"] = options.model
    client, handler = start_trace(trace_settings(), result.trace)
    try:
        RunnableLambda(respond).invoke(question, config={
            "run_name": name, "metadata": metadata, "tags": ["mudita-demo"],
            "callbacks": [handler] if handler is not None else [],
        })
    except Exception as error:
        result.error = retrieval.safe_message(error)
    finally:
        finish_trace(client, handler, result.trace)
    return result
