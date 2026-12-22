"""Run the three Stage 2 questions against an existing index, without writing to it."""

import csv

from ingest import ROOT
from pipeline import run_question
from retrieval import RetrievalError, get_settings, safe_message


def questions():
    with (ROOT / "evaluation/questions.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["question_id"] in {"Q01", "Q08", "Q14"}:
                yield row["question_id"], row["question"], row["expected_source_ids"].split(";")


def run_checks():
    settings = get_settings()
    for code, question, expected in questions():
        print(f"\n{code}  {question}")
        result = run_question(settings, None, question, case=code)
        if result.trace.trace_id:
            print("Langfuse trace ID", result.trace.trace_id)
        if result.trace.warning:
            print(result.trace.warning)
        if result.error:
            raise RetrievalError(result.error)
        results = result.passages
        for rank, (doc, distance) in enumerate(results, 1):
            meta = doc.metadata
            print(f"  {rank}. {meta['doc_id']}  {meta['source_file']}  {meta['chunk_id']}  distance={distance}")
            print(doc.page_content, "\n")
        found = {doc.metadata["doc_id"] for doc, _ in results}
        missing = set(expected) - found
        print("Expected sources missing:", ", ".join(sorted(missing)) or "none")
    print("\nReview the passages too. Matching a source ID alone does not prove the text supports the question.")


if __name__ == "__main__":
    try:
        run_checks()
    except Exception as error:
        raise SystemExit(safe_message(error)) from None
