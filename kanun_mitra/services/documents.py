"""Document registry: one row per ingested file (vectors live in Qdrant, keyed by document_id)."""
import hashlib
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from kanun_mitra.db.models import Document, DocumentStatus, DocumentTarget, Organization, User
from kanun_mitra.services.audit import log_event
from kanun_mitra.services.errors import Conflict, NotFound

ACTIVE_STATUSES = (DocumentStatus.PROCESSING, DocumentStatus.READY)


@dataclass(frozen=True)
class DocumentInfo:
    id: uuid.UUID
    filename: str
    target: DocumentTarget
    organization_id: Optional[uuid.UUID]
    organization_name: Optional[str]
    collection_name: str
    status: DocumentStatus
    page_count: int
    chunk_count: int
    uploaded_by: Optional[str]
    error: Optional[str]
    created_at: datetime


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def find_active_duplicate(
    session: Session, content_sha256: str, target: DocumentTarget, organization_id: Optional[uuid.UUID]
) -> Optional[uuid.UUID]:
    org_cond = Document.organization_id.is_(None) if organization_id is None else Document.organization_id == organization_id
    return session.scalar(
        select(Document.id).where(
            Document.content_sha256 == content_sha256,
            Document.target == target,
            org_cond,
            Document.status.in_(ACTIVE_STATUSES),
        )
    )


def register_document(
    session: Session,
    *,
    filename: str,
    content_sha256: str,
    target: DocumentTarget,
    organization_id: Optional[uuid.UUID],
    collection_name: str,
    uploaded_by: Optional[uuid.UUID],
) -> uuid.UUID:
    """Create a 'processing' row. Raises Conflict if identical content is already active in that place."""
    if find_active_duplicate(session, content_sha256, target, organization_id):
        raise Conflict(f"'{filename}' was already ingested here (identical content).")
    doc = Document(
        filename=filename,
        content_sha256=content_sha256,
        target=target,
        organization_id=organization_id,
        collection_name=collection_name,
        uploaded_by=uploaded_by,
        status=DocumentStatus.PROCESSING,
    )
    session.add(doc)
    try:
        session.flush()
    except IntegrityError as e:
        if getattr(getattr(e, "orig", None), "sqlstate", None) == "23505":  # unique_violation: concurrent duplicate
            raise Conflict(f"'{filename}' was already ingested here (identical content).") from e
        raise
    log_event(session, "document.upload", actor_id=uploaded_by, target_type="document", target_id=doc.id,
              details={"filename": filename, "target": target.value,
                       "organization_id": str(organization_id) if organization_id else None})
    return doc.id


def _get(session: Session, document_id: uuid.UUID) -> Document:
    doc = session.get(Document, document_id)
    if doc is None:
        raise NotFound("Document not found.")
    return doc


def mark_ready(session: Session, document_id: uuid.UUID, *, page_count: int, chunk_count: int) -> None:
    doc = _get(session, document_id)
    doc.status, doc.page_count, doc.chunk_count, doc.error = DocumentStatus.READY, page_count, chunk_count, None


def mark_failed(session: Session, document_id: uuid.UUID, error: str) -> None:
    doc = _get(session, document_id)
    doc.status, doc.error = DocumentStatus.FAILED, error[:2000]


def mark_deleted(session: Session, document_id: uuid.UUID, *, actor_id: Optional[uuid.UUID] = None) -> None:
    doc = _get(session, document_id)
    doc.status = DocumentStatus.DELETED
    log_event(session, "document.delete", actor_id=actor_id, target_type="document", target_id=document_id,
              details={"filename": doc.filename})


def get_document(session: Session, document_id: uuid.UUID) -> DocumentInfo:
    rows = list_documents(session, document_id=document_id, include_deleted=True)
    if not rows:
        raise NotFound("Document not found.")
    return rows[0]


def list_documents(
    session: Session,
    *,
    target: Optional[DocumentTarget] = None,
    organization_id: Optional[uuid.UUID] = None,
    include_deleted: bool = False,
    document_id: Optional[uuid.UUID] = None,
    limit: int = 500,
) -> list[DocumentInfo]:
    stmt = (
        select(Document, Organization.name, User.username)
        .outerjoin(Organization, Organization.id == Document.organization_id)
        .outerjoin(User, User.id == Document.uploaded_by)
        .order_by(Document.created_at.desc())
        .limit(limit)
    )
    if document_id is not None:
        stmt = stmt.where(Document.id == document_id)
    if target is not None:
        stmt = stmt.where(Document.target == target)
    if organization_id is not None:
        stmt = stmt.where(Document.organization_id == organization_id)
    if not include_deleted:
        stmt = stmt.where(Document.status != DocumentStatus.DELETED)
    return [
        DocumentInfo(d.id, d.filename, d.target, d.organization_id, org_name, d.collection_name, d.status,
                     d.page_count, d.chunk_count, username, d.error, d.created_at)
        for d, org_name, username in session.execute(stmt).all()
    ]


def count_documents(session: Session) -> int:
    return session.scalar(select(func.count(Document.id)).where(Document.status != DocumentStatus.DELETED)) or 0
