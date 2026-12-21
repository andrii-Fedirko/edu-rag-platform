from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IngestRequest(StrictModel):
    title: str = Field(min_length=1, max_length=200)
    content: str | None = Field(default=None, max_length=200000)
    filename: str | None = Field(default=None, max_length=255)


class Citation(StrictModel):
    chunk_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class QuizQuestion(StrictModel):
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)


class QuizGenerateRequest(StrictModel):
    topic: str = Field(min_length=1, max_length=200)
    num_questions: int = Field(default=5, ge=1, le=20)


class QuizResponse(StrictModel):
    topic: str
    questions: list[QuizQuestion] = Field(min_length=1)


class QuizEvaluateRequest(StrictModel):
    question: str = Field(min_length=1, max_length=2000)
    student_answer: str = Field(min_length=1, max_length=8000)
    topic: str = Field(min_length=1, max_length=200)


class EvaluationResponse(StrictModel):
    score: int = Field(ge=0, le=100)
    feedback: str = Field(min_length=1)
    citations: list[Citation]
