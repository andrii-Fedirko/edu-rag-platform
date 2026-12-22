import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from sqlalchemy.orm import Session

from app.agent import evaluate_answer, generate_quiz
from app.db import Attempt, Quiz, create_db_and_tables, get_db
from app.guardrails import GuardrailViolation, validate_user_text
from app.llm import LLMError
from app.rag import ingest_document, ingest_sample_file
from app.schemas import (
    EvaluationResponse,
    IngestRequest,
    QuizEvaluateRequest,
    QuizGenerateRequest,
    QuizResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("learning_api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    create_db_and_tables()
    yield


app = FastAPI(title="Adaptive Education RAG", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        length = request.headers.get("content-length", "0")
        try:
            approx_tokens = int(length) // 4
        except ValueError:
            approx_tokens = 0
        logger.info(
            json.dumps(
                {
                    "endpoint": request.url.path,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    "status": status,
                    "approx_tokens": approx_tokens,
                    "prompt_version": "1.0",
                }
            )
        )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(request: IngestRequest, db: Session = Depends(get_db)):
    try:
        if request.content is not None:
            result = ingest_document(db, request.title, request.content, request.filename or f"{request.title}.txt")
        elif request.filename:
            result = ingest_sample_file(db, request.filename, request.title)
        else:
            raise HTTPException(status_code=422, detail="Provide content or a sample-doc filename")
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/quiz/generate", response_model=QuizResponse)
def quiz_generate(request: QuizGenerateRequest, db: Session = Depends(get_db)):
    try:
        topic = validate_user_text(request.topic, field_name="topic")
        result = generate_quiz(topic, request.num_questions)
        db.add(Quiz(topic=topic, payload=result.model_dump_json()))
        db.commit()
        return result
    except GuardrailViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/quiz/evaluate", response_model=EvaluationResponse)
def quiz_evaluate(request: QuizEvaluateRequest, db: Session = Depends(get_db)):
    try:
        if not request.student_answer.strip():
            raise HTTPException(status_code=422, detail="student_answer must not be empty")
        question = validate_user_text(request.question, field_name="question")
        student_answer = validate_user_text(request.student_answer, field_name="student_answer")
        topic = validate_user_text(request.topic, field_name="topic")
        result = evaluate_answer(question, student_answer, topic)
        db.add(
            Attempt(
                topic=topic,
                question=question,
                student_answer=student_answer,
                score=result.score,
                feedback=result.feedback,
            )
        )
        db.commit()
        return result
    except HTTPException:
        raise
    except GuardrailViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
