from pydantic import BaseModel, Field, field_validator

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=8)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question cannot be blank.")
        return value.strip()

class DocumentCreate(BaseModel):
    title: str = Field(..., min_length=2, max_length=120)
    text: str = Field(..., min_length=20, max_length=100000)

    @field_validator("title", "text")
    @classmethod
    def strip_values(cls, value: str) -> str:
        return value.strip()
