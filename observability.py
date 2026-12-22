"""Opt-in Langfuse setup. No SDK client is created when tracing is off."""

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.parse import urlsplit

from dotenv import dotenv_values

from ingest import ROOT


@dataclass(frozen=True)
class TraceSettings:
    status: str
    public_key: str = field(default="", repr=False)
    secret_key: str = field(default="", repr=False)
    base_url: str = field(default="", repr=False)

    @property
    def enabled(self):
        return bool(self.public_key and self.secret_key and self.base_url)


def trace_settings():
    # Never enable an export based on placeholder values in .env.example.
    values = dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False)

    def setting(name):
        return (os.getenv(name) or values.get(name) or "").strip()

    if setting("LANGFUSE_ENABLED").lower() != "true":
        return TraceSettings("Langfuse is off.")
    public = setting("LANGFUSE_PUBLIC_KEY")
    secret = setting("LANGFUSE_SECRET_KEY")
    url = setting("LANGFUSE_BASE_URL").rstrip("/")
    if not all((public, secret, url)):
        return TraceSettings("Langfuse is off. Set both project keys and LANGFUSE_BASE_URL.")
    try:
        parsed = urlsplit(url)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        valid = parsed.scheme == "https" or (parsed.scheme == "http" and local)
        if not valid or not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment:
            raise ValueError
        _ = parsed.port
    except ValueError:
        return TraceSettings("Langfuse is off. Check the project base URL.")
    return TraceSettings("Langfuse is configured. Questions, passages and answers will be traced.",
                         public, secret, url)


def mask_spans(*, params):
    """Remove authentication details, including key-like strings pasted into a question."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, span in params.spans.items():
        updates, remove = {}, []
        for name, value in span.attributes.items():
            if any(word in name.lower() for word in ("authorization", "api_key", "public_key", "secret_key")):
                remove.append(name)
            elif isinstance(value, str):
                clean = re.sub(r"(?i)\b(?:sk-|pk-lf-|Bearer\s+)[\w.=-]+", "[REDACTED]", value)
                if clean != value:
                    updates[name] = clean
        if updates or remove:
            patches[identifier] = OtelSpanPatch(set_attributes=updates, delete_attributes=remove)
    return MaskOtelSpansResult(span_patches=patches)


@lru_cache(maxsize=1)
def _client(settings):
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider

    return Langfuse(
        public_key=settings.public_key, secret_key=settings.secret_key,
        base_url=settings.base_url, tracer_provider=TracerProvider(),
        mask_otel_spans=mask_spans, timeout=5,
    )


@dataclass
class TraceInfo:
    trace_id: str | None = None
    url: str | None = None
    warning: str | None = None


def start_trace(settings, info):
    if not settings.enabled:
        return None, None
    try:
        from langfuse.langchain import CallbackHandler

        class DemoCallback(CallbackHandler):
            # The SDK copies the exception into the OpenTelemetry status description
            # before the attribute masker runs. Never pass a raw provider error.
            def on_llm_error(self, error, **kwargs):
                super().on_llm_error(RuntimeError("Generation request failed."), **kwargs)

        client = _client(settings)
        # A handler tracks parent/child runs and last_trace_id for one question only.
        return client, DemoCallback(public_key=settings.public_key)
    except Exception:
        info.warning = "Langfuse could not initialise. Continuing without tracing."
        return None, None


def finish_trace(client, handler, info):
    if handler is None:
        return
    try:
        info.trace_id = handler.last_trace_id
        client.flush()
        if info.trace_id:
            info.url = client.get_trace_url(trace_id=info.trace_id)
        else:
            info.warning = "Langfuse did not produce a trace ID. Check the SDK configuration."
    except Exception:
        info.warning = "Could not confirm the Langfuse trace. Check your project and connection."
