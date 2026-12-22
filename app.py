"""Demo questions, retrieved evidence, cited answers and optional Langfuse tracing."""

import json
from collections import Counter

import streamlit as st

import visuals
from check_answers import initial_questions, run_checks
from ingest import ROOT, load_documents, split_documents, split_settings
from observability import TraceInfo, trace_settings
from pipeline import run_question
from rag import chat_settings
from retrieval import get_settings, index_metadata, safe_message, saved_index_problem

st.set_page_config(page_title="Mudita Meraki · Demo assistant", page_icon="🕯️", layout="wide")
visuals.theme()


def show_trace(trace):
    if trace.warning:
        st.warning(trace.warning)
    if trace.trace_id:
        if trace.url:
            st.link_button("Open trace in Langfuse", trace.url)
        st.caption(f"Trace ID · {trace.trace_id} · Confirm delivery in your Langfuse project.")


def show_results(query, result):
    results, answer, error = result.passages, result.answer, result.error
    st.caption(query)
    if error:
        st.error(error)
    if answer:
        with st.container(key="answer"):
            st.subheader("Demo answer")
            st.text(answer.text)
            if answer.citations:
                st.html('<div class="eyebrow">Cited sources</div>')
                for source_id in answer.citations:
                    meta = next(doc.metadata for doc, _ in results if doc.metadata["doc_id"] == source_id)
                    st.markdown(f"**[{source_id}]** · `{meta['source_file']}` · {meta['version']}")
                st.caption("Each cited ID was retrieved. Check the passages to verify the claims.")
            else:
                st.caption("No sources cited. This reply requests details or reports missing information.")

    show_trace(result.trace)
    if not results:
        if not error:
            st.info("No matching passages were returned.")
        return
    with st.expander(f"Evidence · {len(results)} retrieved passages", expanded=answer is None):
        visuals.distance_chart([(doc.metadata, dist) for doc, dist in results], answer.citations if answer else ())
        st.caption("Distance measures how close two vectors are. It does not measure answer confidence.")
        for rank, (doc, distance) in enumerate(results, 1):
            meta = doc.metadata
            with st.container(border=True):
                st.markdown(f"**{rank}. {meta['doc_id']}** · `{meta['source_file']}` · {meta['version']}")
                st.caption(f"{meta['chunk_id']} · Raw distance {distance}")
                st.code(doc.page_content, language=None, wrap_lines=True)
                st.json(meta, expanded=False)


def checks_panel(config, disabled):
    st.subheader("Check five demo questions")
    with st.container(border=True):
        st.caption(
            "Run Q01, Q08, Q14, Q19 and Q16 with the same retrieval and answer settings. "
            "This uses API credits and saves a new local report in evaluation/."
        )
        if st.button("Run five checks", disabled=disabled):
            st.session_state.pop("checks", None)
            status = st.empty()
            try:
                path, report = run_checks(config, lambda code: status.info(f"Checking {code}…"))
                st.session_state.checks = (path.name, report)
            except Exception as error:
                st.error(safe_message(error))
            finally:
                status.empty()
        if "checks" in st.session_state:
            filename, report = st.session_state.checks
            st.caption(f"Saved evaluation/{filename} · {report['chat']['model']}")
            for row in report["results"]:
                st.text(f"{row['id']}  {row['question']}")
                if "error" in row:
                    st.error(row["error"])
                else:
                    st.text(row["answer"]["text"])
                st.caption("Retrieved chunks · " + ", ".join(p["chunk_id"] for p in row.get("retrieved", [])))
                if "trace" in row:
                    show_trace(TraceInfo(**row["trace"]))


def local_example(code):
    path = ROOT / "evaluation/stage4_examples.json"
    try:
        example = json.loads(path.read_text(encoding="utf-8"))[code]
    except (OSError, ValueError, KeyError):
        st.warning("The saved trace example is unavailable. See VALIDATION.md.")
        return
    root = example["chain"]
    docs = example["retriever"]["output"]
    with st.container(key="savedanswer"):
        st.html('<div class="eyebrow">Saved question</div>')
        st.text(root["input"])
        st.html('<div class="eyebrow">Recorded answer</div>')
        st.text(root["output"]["text"])
    visuals.distance_chart([(doc["metadata"], doc["metadata"]["distance"]) for doc in docs],
                           root["output"]["citations"])
    rank = 1 if code == "Q01" else 3
    doc = docs[rank - 1]
    with st.container(border=True):
        st.markdown(f"**Supporting passage at rank {rank}** · `{doc['metadata']['chunk_id']}`")
        st.text(doc["page_content"])
    with st.expander("Trace data · local replay"):
        st.caption("This offline trace ID exists only in the example file. The retrieval and generation steps have the same parent ID.")
        st.json(example, expanded=1)


def trace_panel(disabled):
    tracing = trace_settings()
    st.subheader("Trace explorer")
    st.write("Follow a saved question from the retrieved passages to its cited answer. No API credits are used.")
    with st.container(key="replays"):
        preview = st.radio("Choose an example", ["Q01 · Catalogue answer", "Q16 · Missing information"],
                           index=None, horizontal=True)
    if preview:
        local_example(preview[:3])
    st.subheader("Live Langfuse traces")
    with st.container(border=True):
        st.write(tracing.status)
        if not tracing.enabled:
            st.caption("Set LANGFUSE_ENABLED=true, both project keys and LANGFUSE_BASE_URL in .env. "
                       "Restart the app after setup. See README.md for instructions.")
        st.caption("Each button runs a new question using API credits. Find the returned trace ID in your Langfuse project.")
        selected = None
        with st.container(horizontal=True):
            for code, label in (("Q01", "Q01 · Product price"), ("Q16", "Q16 · Missing order status")):
                if st.button(label, disabled=disabled or not tracing.enabled):
                    selected = code
    return selected


def settings():
    try:
        config = get_settings()
    except Exception as error:
        st.warning(safe_message(error))
        st.stop()

    try:
        options = chat_settings(config)
    except Exception as error:
        options = None
        st.warning(safe_message(error))
    problems = []
    if not config.key:
        problems.append(config.missing_key)
    expected = index_metadata(config, chunks)
    index_ready = False
    try:
        problem = saved_index_problem(config, expected)
        index_ready = not problem
        if problem:
            problems.append(problem)
    except Exception as error:
        problems.append(safe_message(error))
    return config, options, problems, expected, index_ready


def fill_question(question):
    st.session_state.user_question = question


def question_box(config, options, problems):
    with st.container(key="hero"):
        st.html("""<div class="hero-copy"><h1>Product &amp; Policy Assistant</h1>
            <p>Explore our demo candles, care instructions, shipping and returns.</p></div>""")
        with st.form("search_form", border=False):
            field, primary, secondary = st.columns([5.3, 1.28, 1.82], vertical_alignment="center")
            with field:
                question = st.text_input("Question", key="user_question", label_visibility="collapsed",
                                         placeholder="Ask a question about the collection…")
            with primary:
                ask = st.form_submit_button("Ask", type="primary", width="stretch", icon=":material/arrow_forward:",
                                            icon_position="right", disabled=bool(problems) or not options)
            with secondary:
                search_only = st.form_submit_button("Search only", width="stretch", disabled=bool(problems))
        with st.container(key="ideas", horizontal=True, vertical_alignment="center"):
            st.caption("Try asking", width="content")
            for label, prompt in (
                ("Candle prices", "What are the size and demo price of DEMO-LAV-06?"),
                ("Free shipping", "Do I get free shipping on a USD 70 order after discounts?"),
                ("Returns", "A candle delivered three days ago seems defective. I have used it. What should I do?"),
            ):
                st.button(label, on_click=fill_question, args=(prompt,), help="Fill the question without sending it")
    if problems:
        st.info(" ".join(problems) + " Saved examples are available in Trace explorer.")
    with st.container(key="privacy"):
        st.caption(f"Synthetic demo data · {config.provider_name} receives your question and, for Ask, up to "
                   f"{config.k} passages. Leave personal details out. {trace_settings().status}")
    return question, ask, search_only


def session_result(key, question, ask, submit, case=None):
    if problems:
        st.session_state.pop(key, None)
    elif submit:
        st.session_state.pop(key, None)
        with st.spinner("Retrieving evidence and checking citations…" if ask else "Finding passages…"):
            result = run_question(config, options if ask else None, question, case=case)
        st.session_state[key] = (signature, question.strip(), result)
    previous = st.session_state.get(key)
    if previous and len(previous) == 3 and previous[0] == signature:
        show_results(*previous[1:])
        return previous[2]


try:
    size, overlap = split_settings()
    documents = load_documents()
    chunks = split_documents(documents, size, overlap)
except (OSError, ValueError) as error:
    st.error(f"Could not prepare the demo sources. {error}")
    st.stop()


config, options, problems, expected, index_ready = settings()
signature = (config.directory, config.collection, config.k, expected, options)
visuals.masthead(len(documents), len(chunks), index_ready)
assistant, explorer, library, checks = st.tabs(
    ["Assistant", "Trace explorer", "Source library", "Checks"], key="workspace"
)
with assistant:
    question, ask, search_only = question_box(config, options, problems)
    last = session_result("retrieved", question, ask, ask or search_only)
    if not last or last.passages:
        visuals.workflow(len(documents), len(chunks), config.k, last)
    with st.expander("Model and access details"):
        st.write("This demo has no live order, inventory or refund access. All business facts are fictional.")
        st.caption(f"Embedding model: {config.model}")
        if options:
            st.caption(f"Chat model: {options.model}")
        st.caption(trace_settings().status)

with explorer:
    case = trace_panel(bool(problems) or not options)
    chosen = dict(initial_questions())[case] if case else ""
    session_result("trace_result", chosen, True, bool(case), case)

with checks:
    checks_panel(config, bool(problems) or not options)

with library:
    counts = Counter(chunk.metadata["doc_id"] for chunk in chunks)
    visuals.source_chart(documents, counts)
    st.caption(
        f"Each chunk contains up to {size} characters. The target overlap is {overlap} characters. "
        "Paragraph and line breaks can reduce the overlap."
    )
    rows = []
    for document in documents:
        meta = document.metadata
        rows.append({
            "Source ID": meta["doc_id"],
            "File": meta["source_file"],
            "Version": meta["version"],
            "Characters": len(document.page_content),
            "Chunks": counts[meta["doc_id"]],
        })
    st.table(rows, hide_index=True, border="horizontal")

    labels = [f"{doc.metadata['doc_id']} · {doc.metadata['title']}" for doc in documents]
    selection = st.selectbox("Choose a source to inspect", labels)
    source = documents[labels.index(selection)]
    source_id = source.metadata["doc_id"]
    passages = [chunk for chunk in chunks if chunk.metadata["doc_id"] == source_id]

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Original Markdown")
        st.caption(f"{source.metadata['source_file']} · {source.metadata['version']}")
        st.code(source.page_content, language=None, wrap_lines=True)
        with st.expander("Source metadata"):
            st.json(source.metadata)

    with right:
        st.subheader("Chunks")
        tabs = st.tabs([f"Chunk {i}" for i in range(1, len(passages) + 1)])
        for tab, chunk in zip(tabs, passages):
            with tab:
                start = chunk.metadata["start_index"]
                length = len(chunk.page_content)
                st.caption(f"{length} characters · Starts at position {start} (counting from 0)")
                st.code(chunk.page_content, language=None, wrap_lines=True)
                st.markdown("**Chunk metadata**")
                st.json(chunk.metadata)
