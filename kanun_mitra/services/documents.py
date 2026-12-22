"""Document registry: one row per ingested file (vectors live in Qdrant, keyed by document_id)."""
import hashlib
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional


from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from kanun_mitra.config import settings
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


def expire_stale_processing(session: Session, minutes: Optional[int] = None) -> list[tuple[uuid.UUID, str]]:
    """Mark 'processing' rows without a heartbeat for `minutes` as failed (e.g. the process crashed).

    Live jobs heartbeat every INGEST_KEEPALIVE_SECONDS, also while queued. Returns the expired
    (document_id, collection_name) pairs: the caller must delete their partial vectors."""
    minutes = settings.INGEST_STALE_MINUTES if minutes is None else minutes
    cutoff = func.now() - timedelta(minutes=minutes)
    result = session.execute(
        update(Document)
        .where(Document.status == DocumentStatus.PROCESSING, Document.updated_at < cutoff)
        .values(status=DocumentStatus.FAILED, error=f"Interrupted: no progress for {minutes} minutes.")
        .returning(Document.id, Document.collection_name)
    )
    return [(row.id, row.collection_name) for row in result]


def find_active_duplicate(
    session: Session, content_sha256: str, target: DocumentTarget, organization_id: Optional[uuid.UUID]
) -> Optional[tuple[uuid.UUID, DocumentStatus]]:
    org_cond = Document.organization_id.is_(None) if organization_id is None else Document.organization_id == organization_id
    row = session.execute(
        select(Document.id, Document.status).where(
            Document.content_sha256 == content_sha256,
            Document.target == target,
            org_cond,
            Document.status.in_(ACTIVE_STATUSES),
        )
    ).first()
    return (row[0], row[1]) if row else None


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
    expire_stale_processing(session)
    duplicate = find_active_duplicate(session, content_sha256, target, organization_id)
    if duplicate:
        state = "is currently being ingested" if duplicate[1] == DocumentStatus.PROCESSING else "was already ingested"
        raise Conflict(f"'{filename}' {state} here (identical content).")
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


def _transition_from_processing(session: Session, document_id: uuid.UUID, **values) -> bool:
    """Atomically update a document only while it is still 'processing'. Returns False otherwise
    (e.g. it was deleted or expired as stale meanwhile)."""
    result = session.execute(
        update(Document)
        .where(Document.id == document_id, Document.status == DocumentStatus.PROCESSING)
        .values(updated_at=func.now(), **values)
    )
    return (result.rowcount or 0) == 1


def heartbeat(session: Session, document_id: uuid.UUID) -> bool:
    """Signal progress on a long ingestion (keeps it from being expired as stale)."""
    return _transition_from_processing(session, document_id)


def mark_ready(session: Session, document_id: uuid.UUID, *, page_count: int, chunk_count: int) -> bool:
    return _transition_from_processing(session, document_id, status=DocumentStatus.READY,
                                       page_count=page_count, chunk_count=chunk_count, error=None)


def mark_failed(session: Session, document_id: uuid.UUID, error: str) -> bool:
    ok = _transition_from_processing(session, document_id, status=DocumentStatus.FAILED, error=error[:2000])
    if ok:
        log_event(session, "document.ingest_failed", target_type="document", target_id=document_id,
                  details={"error": error[:500]})
    return ok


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
    organization_ids: Optional[list[uuid.UUID]] = None,
    limit: int = 500,
) -> list[DocumentInfo]:
    """`organization_ids` restricts to documents of those organizations (an empty list matches nothing)."""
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
    if organization_ids is not None:
        stmt = stmt.where(Document.organization_id.in_(organization_ids))
    if not include_deleted:
        stmt = stmt.where(Document.status != DocumentStatus.DELETED)
    return [
        DocumentInfo(d.id, d.filename, d.target, d.organization_id, org_name, d.collection_name, d.status,
                     d.page_count, d.chunk_count, username, d.error, d.created_at)
        for d, org_name, username in session.execute(stmt).all()
    ]


def count_documents(session: Session) -> int:
    return session.scalar(select(func.count(Document.id)).where(Document.status != DocumentStatus.DELETED)) or 0
