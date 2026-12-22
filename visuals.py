"""Local, responsive illustrations and charts. No external assets or JavaScript."""

from base64 import b64encode
from html import escape

import streamlit as st

from ingest import ROOT


ART = ROOT / "ui"
LOGO = "data:image/png;base64," + b64encode((ART / "Transparentlogo.png").read_bytes()).decode("ascii")

ICONS = {
    "question": '<path d="M5 4h22a3 3 0 0 1 3 3v13a3 3 0 0 1-3 3H14l-8 6v-6H5a3 3 0 0 1-3-3V7a3 3 0 0 1 3-3Z M9 11h14M9 16h9"/>',
    "vector": '<path d="m7 8 9 7 9-9M7 8v16l9-9 10 9M16 15v12"/><g fill="currentColor" stroke="none"><circle cx="7" cy="8" r="3"/><circle cx="7" cy="24" r="3"/><circle cx="16" cy="15" r="3.4"/><circle cx="25" cy="6" r="3"/><circle cx="26" cy="24" r="3"/><circle cx="16" cy="27" r="2.6"/></g>',
    "store": '<ellipse cx="15" cy="7" rx="12" ry="4.5"/><path d="M3 7v17c0 3 6 5 13 4M27 7v6M3 15c0 3 7 4.5 12 4.5"/><circle cx="23" cy="21" r="5.7"/><path d="m27 25 4 4"/>',
    "docs": '<path d="M11 3h16v21H11ZM6 8H4v21h16v-1M15 9h8M15 13.5h8M15 18h5"/>',
    "answer": '<path d="M13 4H6v24h20v-8M11 15l4 4 7-7M24 1q0 7 7 7-7 0-7 7 0-7-7-7 7 0 7-7Z"/>',
}


def svg_url(svg):
    return "data:image/svg+xml;base64," + b64encode(svg.encode("utf-8")).decode("ascii")


def theme():
    # Streamlit strips inline SVG from HTML. Load the local artwork via CSS.
    css = (ART / "style.css").read_text(encoding="utf-8")
    for name, paths in ICONS.items():
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" fill="none"
            stroke="currentColor" stroke-width="1.75" stroke-linecap="round"
            stroke-linejoin="round">{paths}</svg>"""
        css += f'.node.{name}::before {{mask: url("{svg_url(svg)}") center / contain no-repeat}}'
    st.html("<style>" + css + "</style>")


def masthead(sources, chunks, ready):
    state = "Index ready" if ready else "Index unavailable"
    st.html(f"""<div class="mast">
      <div class="brand"><img src="{LOGO}" alt="Mudita Meraki — candles with a tinge of art"></div>
      <div class="stats"><span class="status {'' if ready else 'off'}">{state}</span>
      <span>{sources} sources &nbsp;·&nbsp; {chunks} passages</span><span class="demo">DEMO</span></div>
    </div>""")


def workflow(source_count, chunk_count, limit, result=None):
    """The first view explains the design. After a query the last steps use its results."""
    answer = result.answer if result else None
    count = len(result.passages) if result else min(chunk_count, limit)
    matches = len({d.metadata["doc_id"] for d, _ in result.passages}) if result else 0
    ending = "Answer with citations"
    detail = "The model receives the question and retrieved text. The app checks that each citation refers to a retrieved source."
    if result:
        if answer:
            n = len(answer.citations)
            ending = f"{n} cited source" + ("" if n == 1 else "s")
            if n:
                detail += " Cited here: " + ", ".join(answer.citations) + "."
            elif answer.kind == "clarification":
                ending = "Clarification needed"
        elif result.error:
            ending = "Answer unavailable"
            detail = "The request did not produce a validated answer. See the message above."
        else:
            ending = "Search only"
            detail = "This search stopped after retrieval. Choose Ask to also generate an answer."
    steps = [
        ("question", "Question", "Your own words", "Each question starts a new search. You can ask about products, care, shipping or returns."),
        ("vector", "Embedding", "Text to numbers", "The embedding model converts the meaning of your question into a list of numbers called a vector."),
        ("store", "Chroma search", f"{chunk_count} passages", f"Chroma compares your vector with the stored vectors from {source_count} Markdown documents on this computer."),
        ("docs", "Evidence", f"{count} matches" if result else f"Up to {count} matches",
         (f"The search returned passages from {matches} sources. " if result else "") +
         "Every passage keeps its filename, version and source ID. A smaller distance means a closer match."),
        ("answer", "Response", ending, detail),
    ]
    nodes = []
    for icon, title, subtitle, explanation in steps:
        nodes.append(f"""<details><summary><span class="node {icon}" aria-hidden="true"></span>
          <b>{title}</b><small>{escape(subtitle)}</small></summary>
          <div class="explain">{escape(explanation)}</div></details>""")
    title = "How it works" if not result else "Your question’s path"
    st.html(f"""<section class="panel"><div class="split-title"><div class="display">{title}</div>
      <div class="hint">Select a step to explore it</div></div>
      <div class="path">{''.join(nodes)}</div></section>""")


def _chart(title, unit, bars, footer):
    largest = max((number for _, number, _ in bars), default=0) or 1
    rows = []
    for label, number, cited in bars:
        formatted = str(number) if isinstance(number, int) else f"{number:.3f}"
        marker = " <em>· cited source</em>" if cited else ""
        rows.append(f"""<div class="chart-row {'cited' if cited else ''}">
          <span class="bar-title">{escape(label)}{marker}</span>
          <span class="rail"><span style="width:{100 * number / largest:.2f}%"></span></span>
          <strong>{formatted}</strong></div>""")
    st.html(f"""<section class="panel"><div class="split-title"><div class="display">{title}</div>
        <div class="eyebrow">{unit}</div></div><div class="chart">{''.join(rows)}</div>
        <div class="chart-foot">{escape(footer)}</div></section>""")


def distance_chart(items, citations):
    bars = [(f"{i}. {meta['chunk_id']}", float(distance), meta["doc_id"] in citations)
            for i, (meta, distance) in enumerate(items, 1)]
    _chart("Passage ranking", "Chroma distance", bars,
           "Shorter bars are closer matches. A citation applies to the whole document. "
           "Check each passage to see which one supports the answer.")


def source_chart(documents, counts):
    bars = [(doc.metadata["title"].removeprefix("Demo ").capitalize(), counts[doc.metadata["doc_id"]], False)
            for doc in documents]
    _chart("Passages by source", f"{sum(counts.values())} passages", bars,
           "Each source is split separately. Longer bars indicate more passages in the knowledge base.")
