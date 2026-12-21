import json
import re
from pathlib import Path

from pydantic import ValidationError

from app.agent import evaluate_answer
from app.config import settings
from app.db import SessionLocal, create_db_and_tables
from app.rag import ingest_sample_file, retrieve, use_ephemeral_collection
from app.schemas import EvaluationResponse

ROOT = Path(__file__).resolve().parent.parent


def run_evals() -> int:
    create_db_and_tables()
    use_ephemeral_collection()
    db = SessionLocal()
    passed = 0
    failures = []
    try:
        cases = [
            json.loads(line)
            for line in (ROOT / "evals" / "golden.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(f"LLM_PROVIDER={settings.llm_provider}; indexed in-memory for a clean, repeatable run")
        print("Pass criteria: expected source retrieved, valid response with citations, every expected keyword in retrieved text.")
        if settings.llm_provider == "mock":
            print("Mock criterion: feedback and score must exactly match the deterministic supported-term count from retrieved chunks.")
        indexed_sources = set()
        for case in cases:
            if case["filename"] not in indexed_sources:
                ingest_sample_file(db, case["filename"], case["topic"])
                indexed_sources.add(case["filename"])
        for number, case in enumerate(cases, start=1):
            # All golden documents are indexed once before any case is evaluated.
            chunks = retrieve(f"{case['topic']} {case['question']}")
            print(f"\nCase {number}: {case['question']}")
            print(f"Expected answer: {case['expected_answer']}")
            print(f"Expected keywords: {', '.join(case['keywords'])}")
            print("Retrieved chunks:")
            for chunk in chunks:
                print(f"  [{chunk['chunk_id']}] source={chunk['source']}: {chunk['text']}")

            if not any(chunk["source"] == case["filename"] for chunk in chunks):
                failures.append(f"case {number}: expected source {case['filename']} was not retrieved")
                continue
            result = evaluate_answer(case["question"], case["expected_answer"], case["topic"])
            try:
                validated = EvaluationResponse.model_validate(result.model_dump())
            except ValidationError as exc:
                failures.append(f"case {number}: schema: {exc}")
                continue
            print(f"Mock/LLM answer text: {validated.feedback}")
            expected_words = {word.casefold() for word in case["keywords"]}
            retrieved_text = " ".join(chunk["text"] for chunk in chunks).casefold()
            actual_words = set(re.findall(r"[\w]+(?:-[\w]+)*", retrieved_text))
            if not validated.citations:
                failures.append(f"case {number}: missing citations")
            elif not expected_words.issubset(actual_words):
                missing = sorted(expected_words - actual_words)
                failures.append(f"case {number}: expected keywords absent from retrieved evidence: {missing}")
            elif settings.llm_provider == "mock":
                answer_words = sorted(
                    {
                        word.lower()
                        for word in re.findall(r"\w{4,}", case["expected_answer"])
                        if re.search(rf"\b{re.escape(word)}\b", retrieved_text, re.IGNORECASE)
                    }
                )
                expected_feedback = (
                    "Mock evaluation: supported terms found in retrieved notes: " + ", ".join(answer_words) + "."
                    if answer_words
                    else "Mock evaluation: no answer terms were found in the retrieved notes."
                )
                expected_score = min(100, len(answer_words) * 12)
                if validated.feedback != expected_feedback or validated.score != expected_score:
                    failures.append(f"case {number}: mock feedback/score is not deterministic for retrieved evidence")
                else:
                    passed += 1
            else:
                passed += 1
    finally:
        db.close()
    print(f"\nEvaluation report: {passed}/{len(cases)} passed")
    for failure in failures:
        print(f"- {failure}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(run_evals())
