from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    email: EmailStr
    role: str


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=128)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class RefreshIn(BaseModel):
    refresh_token: str


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: UserOut


class ChildCreate(BaseModel):
    pseudonym: str = Field(min_length=1, max_length=80)
    age_band: Literal["6-8", "9-12"]


class ChildOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    pseudonym: str
    age_band: str


class ConsentIn(BaseModel):
    child_id: str
    purpose: Literal["practice_activities", "research_evaluation", "specialist_review"]
    version: str = Field(min_length=1, max_length=40)
    granted: bool


class ScenarioIn(BaseModel):
    id: str = Field(pattern=r"^[A-Z0-9_-]{3,100}$")
    age_band: Literal["6-8", "9-12"]
    skill_goal: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=1000)
    acceptable_intents: list[str] = Field(min_length=1, max_length=20)
    hint: str = Field(max_length=500)
    scripted_responses: dict[str, str]


class ScenarioOut(ScenarioIn):
    review_status: str
    version: int


class SessionCreate(BaseModel):
    child_id: str
    goal: str = Field(min_length=1, max_length=100)


class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    child_id: str
    goal: str
    started_at: datetime
    ended_at: datetime | None


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    modality: Literal["text", "aac", "speech_transcript", "sign_text"] = "text"
    scenario_id: str | None = None
    intent: str | None = Field(default=None, max_length=100)
    confidence: float | None = Field(default=None, ge=0, le=1)


class MessageOut(BaseModel):
    response: str
    needs_clarification: bool
    source_scenario_id: str | None


class EventIn(BaseModel):
    event_id: str
    scenario_id: str | None = None
    modality: Literal["text", "aac", "speech_transcript", "sign_text"]
    outcome: Literal["completed", "retry", "help_requested", "skipped"]
    retries: int = Field(default=0, ge=0, le=100)
    occurred_at: datetime


class ReviewIn(BaseModel):
    rubric: dict[str, int | bool | str] = Field(min_length=1, max_length=30)
    note: str | None = Field(default=None, max_length=2000)
