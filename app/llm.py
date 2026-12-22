import hashlib
import json
import math
import re
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from app.config import settings


class LLMError(RuntimeError):
    pass


def _mock_result(task: str, payload: dict[str, Any]) -> dict[str, Any]:
    chunks = payload.get("retrieved_chunks", [])
    citations = [
        {"chunk_id": chunk["chunk_id"], "source": chunk["source"], "quote": chunk["text"][:220]}
        for chunk in chunks[:2]
    ]
    if not citations:
        citations = []
    if task == "generate_quiz":
        questions = []
        for index in range(payload["num_questions"]):
            questions.append(
                {
                    "question": f"What is an important concept in {payload['topic']}? (Question {index + 1})",
                    "expected_answer": f"Explain the key idea using the provided notes about {payload['topic']}.",
                    "citations": citations,
                }
            )
        return {"topic": payload["topic"], "questions": questions}

    answer = payload["student_answer"]
    reference = " ".join(chunk["text"] for chunk in chunks)
    words = sorted({word.lower() for word in re.findall(r"\w{4,}", answer)})
    matched_words = [word for word in words if re.search(rf"\b{re.escape(word)}\b", reference, re.IGNORECASE)]
    score = min(100, len(matched_words) * 12)
    if matched_words:
        feedback = "Mock evaluation: supported terms found in retrieved notes: " + ", ".join(matched_words) + "."
    else:
        feedback = "Mock evaluation: no answer terms were found in the retrieved notes."
    return {
        "score": score,
        "feedback": feedback,
        "citations": citations,
    }


def _validate_result(result: Any, schema: type[BaseModel]) -> dict[str, Any]:
    try:
        return schema.model_validate(result).model_dump(mode="json")
    except ValidationError as exc:
        raise LLMError(f"LLM response does not match {schema.__name__}: {exc}") from exc


def _request_error(provider: str, operation: str, exc: httpx.HTTPError) -> LLMError:
    if isinstance(exc, httpx.TimeoutException):
        timeout = settings.ollama_timeout_sec if provider.casefold() == "ollama" else 90
        return LLMError(f"{provider} {operation} request timed out after {timeout} seconds")
    if isinstance(exc, httpx.HTTPStatusError):
        detail = exc.response.text[:500]
        return LLMError(f"{provider} {operation} request failed with HTTP {exc.response.status_code}: {detail}")
    return LLMError(f"Could not reach {provider} for {operation}: {exc}")


def generate_json(
    task: str,
    payload: dict[str, Any],
    system_prompt: str,
    schema: type[BaseModel],
) -> dict[str, Any]:
    if settings.llm_provider == "mock":
        return _validate_result(_mock_result(task, payload), schema)

    user_prompt = json.dumps(payload, ensure_ascii=False)
    provider = settings.llm_provider
    try:
        with httpx.Client(timeout=settings.ollama_timeout_sec if provider == "ollama" else 90) as client:
            if provider == "ollama":
                response = client.post(
                    f"{settings.ollama_base_url.rstrip('/')}/api/chat",
                    json={
                        "model": settings.ollama_chat_model,
                        "stream": False,
                        "format": "json",
                        "options": {"temperature": 0.2},
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                response.raise_for_status()
            else:
                if not settings.openai_api_key:
                    raise LLMError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
                response = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                    json={
                        "model": settings.openai_chat_model,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                response.raise_for_status()
    except httpx.HTTPError as exc:
        raise _request_error(provider, "chat", exc) from exc

    try:
        body = response.json()
        if provider == "ollama":
            content = body["message"]["content"]
        else:
            content = body["choices"][0]["message"]["content"]
        result = json.loads(content)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"{provider} returned invalid JSON or an invalid chat response: {exc}") from exc
    if not isinstance(result, dict):
        raise LLMError("LLM response must be a JSON object")
    return _validate_result(result, schema)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if settings.llm_provider == "ollama":
        try:
            with httpx.Client(timeout=settings.ollama_timeout_sec) as client:
                response = client.post(
                    f"{settings.ollama_base_url.rstrip('/')}/api/embed",
                    json={"model": settings.ollama_embed_model, "input": texts},
                )
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise _request_error("Ollama", "embedding", exc) from exc
        try:
            embeddings = response.json()["embeddings"]
            if (
                not isinstance(embeddings, list)
                or len(embeddings) != len(texts)
                or any(
                    not isinstance(vector, list)
                    or not vector
                    or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in vector)
                    for vector in embeddings
                )
            ):
                raise ValueError("embedding response has an invalid shape or non-finite values")
            return [[float(value) for value in vector] for vector in embeddings]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError(f"Ollama returned an invalid embedding response: {exc}") from exc
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise LLMError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        try:
            with httpx.Client(timeout=90) as client:
                response = client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                    json={"model": settings.openai_embed_model, "input": texts},
                )
                response.raise_for_status()
                return [item["embedding"] for item in response.json()["data"]]
        except (httpx.HTTPError, KeyError) as exc:
            raise LLMError(f"OpenAI embedding request failed: {exc}") from exc

    vectors = []
    for text in texts:
        vector = [0.0] * 4096
        for token in re.findall(r"\w+", text.lower()):
            index = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") % len(vector)
            vector[index] += 1.0
        magnitude = sum(value * value for value in vector) ** 0.5 or 1.0
        vectors.append([value / magnitude for value in vector])
    return vectors
