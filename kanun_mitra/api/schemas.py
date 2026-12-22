"""Pydantic request/response models for the API."""
import uuid
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class UserOut(BaseModel):
    id: uuid.UUID
    username: str
    role: str


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Access-token lifetime in seconds")
    user: UserOut


class RefreshIn(BaseModel):
    refresh_token: str


class PageOut(BaseModel):
    path: str
    label: str


class MeOut(UserOut):
    pages: list[PageOut]
    can_select_llm: bool
    page_allowed: Optional[bool] = None


class OrgOut(BaseModel):
    id: uuid.UUID
    name: str
    slug: str
    is_active: bool = True


class IngestTargetsOut(BaseModel):
    legal: bool
    organizations: list[OrgOut]


class LLMProvidersOut(BaseModel):
    default: str
    options: list[str]


# ---- chats ----
AssistantLiteral = Literal["legal", "organization"]


class ChatOpenIn(BaseModel):
    assistant: AssistantLiteral
    organization_id: Optional[uuid.UUID] = None
    mode: Literal["latest", "new"] = Field(
        "latest", description="latest: open (or create) the newest chat; new: start a chat, reusing an empty newest one")


class ChatOut(BaseModel):
    id: uuid.UUID
    title: str
    assistant: AssistantLiteral
    organization_id: Optional[uuid.UUID]


class MessageOut(BaseModel):
    role: str
    content: str
    sources: Optional[list[dict[str, Any]]] = None
    meta: Optional[dict[str, Any]] = None


class MessagesOut(BaseModel):
    messages: list[MessageOut]
    total: int


class AskIn(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    llm_provider: Optional[str] = None
    stream: bool = True


class AnswerOut(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    refined_queries: list[str]
    timings: dict[str, Any]
    llm_provider: Optional[str]
    message_id: Optional[int]


# ---- documents ----
class DocumentOut(BaseModel):
    id: uuid.UUID
    filename: str
    target: str
    organization_id: Optional[uuid.UUID]
    organization_name: Optional[str]
    status: str
    page_count: int
    chunk_count: int
    uploaded_by: Optional[str]
    error: Optional[str]
    created_at: datetime


class UploadResultOut(BaseModel):
    filename: str
    status: Literal["processing", "duplicate", "rejected"]
    document_id: Optional[uuid.UUID] = None
    error: Optional[str] = None


class UploadOut(BaseModel):
    files: list[UploadResultOut]


# ---- rule books ----
class RuleBookIn(BaseModel):
    industry: str = Field(min_length=1, max_length=200)
    requirements: str = Field(min_length=1, max_length=8000)
    organization_id: Optional[uuid.UUID] = None
    llm_provider: Optional[str] = None


class RuleBookOut(BaseModel):
    id: Optional[uuid.UUID]
    industry: str
    rules: str
    audit: str
    sources: list[dict[str, Any]]
    llm_provider: Optional[str] = None
    saved: bool
    created_at: Optional[datetime] = None


class RuleBookSummaryOut(BaseModel):
    id: uuid.UUID
    industry: str
    requirements: str
    organization_name: Optional[str]
    llm_provider: Optional[str]
    created_at: datetime


# ---- admin ----
class MemberOut(BaseModel):
    user_id: uuid.UUID
    username: str
    member_role: str


class AdminOrgOut(OrgOut):
    members: list[MemberOut]


class OrgCreateIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class OrgUpdateIn(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=200)
    is_active: Optional[bool] = None


class OwnersIn(BaseModel):
    user_ids: list[uuid.UUID]


class AdminUserOut(BaseModel):
    id: uuid.UUID
    username: str
    role: str
    is_active: bool
    last_login_at: Optional[datetime]
    created_at: Optional[datetime]


class UserCreateIn(BaseModel):
    username: str
    password: str
    role: Literal["user", "employee", "admin", "developer"]


class UserUpdateIn(BaseModel):
    role: Optional[Literal["user", "employee", "admin", "developer"]] = None
    is_active: Optional[bool] = None


class PasswordIn(BaseModel):
    password: str


class MembershipIn(BaseModel):
    organization_id: Optional[uuid.UUID] = None


class MembershipOut(BaseModel):
    user_id: uuid.UUID
    username: str
    organization_id: Optional[uuid.UUID]
    organization_name: Optional[str]


class AuditEventOut(BaseModel):
    id: int
    created_at: datetime
    actor: Optional[str]
    action: str
    target_type: Optional[str]
    target_id: Optional[str]
    details: Optional[dict[str, Any]]


class AuditPageOut(BaseModel):
    total: int
    page: int
    page_size: int
    events: list[AuditEventOut]
