"""Run the demo checks. Only the question strings enter the retrieval pipeline."""

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone

from ingest import ROOT
from rag import PROMPT, chat_settings
from pipeline import run_question
from retrieval import get_settings, safe_message

CASES = ("Q01", "Q08", "Q14", "Q19", "Q16")


def initial_questions():
    with (ROOT / "evaluation/questions.csv").open(encoding="utf-8-sig", newline="") as file:
        questions = {row["question_id"]: row["question"] for row in csv.DictReader(file)}
    return [(code, questions[code]) for code in CASES]


def run_checks(config, progress=None):
    options = chat_settings(config)
    now = datetime.now(timezone.utc)
    report = {
        "started_utc": now.isoformat(), "provider": config.provider_name,
        "chat": asdict(options), "embedding_model": config.model, "retrieval_k": config.k,
        "prompt": str(PROMPT.relative_to(ROOT).as_posix()), "results": [],
    }
    path = ROOT / "evaluation" / f"stage3_{now:%Y%m%d_%H%M%S_%f}.json"
    for code, question in initial_questions():
        if progress:
            progress(code)
        record = {"id": code, "question": question}
        result = run_question(config, options, question, case=code)
        record["retrieved"] = [
            {**doc.metadata, "distance": score, "text": doc.page_content}
            for doc, score in result.passages
        ]
        if result.answer:
            record["answer"] = asdict(result.answer)
        if result.error:
            record["error"] = result.error
        if result.trace.trace_id or result.trace.warning:
            record["trace"] = asdict(result.trace)
        report["results"].append(record)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if result.error and not result.passages:
            break
    return path, report


if __name__ == "__main__":
    try:
        path, report = run_checks(get_settings(), print)
        print("Saved", path.name)
        for row in report["results"]:
            print(row["id"], row.get("error") or row["answer"]["text"])
        if any("error" in row for row in report["results"]):
            raise SystemExit(1)
    except Exception as error:
        raise SystemExit(safe_message(error)) from None
