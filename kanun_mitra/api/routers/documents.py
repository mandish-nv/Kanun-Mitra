"""Documents: upload (202 + background ingestion), list, status, delete."""
import uuid
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from kanun_mitra.api import schemas
from kanun_mitra.api.deps import CurrentUser, current_user, get_db, require_roles
from kanun_mitra.config import settings
from kanun_mitra.db import session_scope
from kanun_mitra.db.models import DocumentTarget, MemberRole
from kanun_mitra.ingestion import pipeline
from kanun_mitra.services import authz
from kanun_mitra.services import documents as doc_svc
from kanun_mitra.services import organizations as org_svc
from kanun_mitra.services.errors import Conflict

router = APIRouter(prefix="/documents", tags=["documents"])

_READ_CHUNK = 1024 * 1024


def _doc_out(d) -> schemas.DocumentOut:
    return schemas.DocumentOut(
        id=d.id, filename=d.filename, target=d.target.value, organization_id=d.organization_id,
        organization_name=d.organization_name, status=d.status.value, page_count=d.page_count,
        chunk_count=d.chunk_count, uploaded_by=d.uploaded_by, error=d.error, created_at=d.created_at,
    )


def _visible_org_ids(db: Session, user: CurrentUser) -> Optional[list[uuid.UUID]]:
    """None = everything (developer); a list = only these organizations' documents (admin)."""
    if user.role == "developer":
        return None
    if user.role == "admin":
        return [o.id for o in org_svc.orgs_for_member(db, user.id, MemberRole.OWNER)]
    raise HTTPException(status.HTTP_403_FORBIDDEN, "You don't have permission to view documents.")


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    data = bytearray()
    while chunk := await upload.read(_READ_CHUNK):
        data += chunk
        if len(data) > limit:
            raise HTTPException(413,
                                f"'{upload.filename}' is larger than {settings.MAX_UPLOAD_MB} MB.")
    return bytes(data)


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=schemas.UploadOut)
async def upload(
    background: BackgroundTasks,
    files: list[UploadFile] = File(...),
    target: str = Form(..., description="legal | organization"),
    organization_id: Optional[uuid.UUID] = Form(None),
    user: CurrentUser = Depends(current_user),
):
    try:
        ingest_target = authz.IngestTarget(DocumentTarget(target), organization_id)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None

    def _allowed() -> bool:
        with session_scope() as session:
            return authz.can_ingest(session, user.id, user.role, ingest_target)

    if not await run_in_threadpool(_allowed):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You are not allowed to ingest into this target.")

    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    payloads = [(f.filename or f"document_{i + 1}.pdf", await _read_limited(f, limit)) for i, f in enumerate(files)]

    results: list[schemas.UploadResultOut] = []
    jobs: list[tuple[uuid.UUID, bytes, str]] = []
    try:
        for filename, data in payloads:
            if not data.startswith(b"%PDF"):
                results.append(schemas.UploadResultOut(filename=filename, status="rejected", error="Not a PDF file."))
                continue
            try:
                document_id = await run_in_threadpool(pipeline.register_upload, data, filename, ingest_target,
                                                      uploaded_by=user.id)
            except Conflict as e:
                results.append(schemas.UploadResultOut(filename=filename, status="duplicate", error=str(e)))
                continue
            jobs.append((document_id, data, filename))
            results.append(schemas.UploadResultOut(filename=filename, status="processing", document_id=document_id))
    except Exception:
        # Nothing was scheduled: don't leave earlier files of this request stuck in 'processing'.
        await run_in_threadpool(pipeline.abandon_registered, [j[0] for j in jobs],
                                "Upload request failed before processing started.")
        raise
    for document_id, data, filename in jobs:
        background.add_task(pipeline.process_registered_document, document_id, data, filename, ingest_target)
    return schemas.UploadOut(files=results)


@router.get("", response_model=list[schemas.DocumentOut])
def list_documents(
    target: Optional[DocumentTarget] = None,
    org_id: Optional[uuid.UUID] = None,
    user: CurrentUser = Depends(current_user),
    db: Session = Depends(get_db, scope="function"),
):
    visible = _visible_org_ids(db, user)
    if visible is not None:
        if target == DocumentTarget.LEGAL:
            return []
        if org_id is not None and org_id not in visible:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "You don't have access to this organization.")
    docs = doc_svc.list_documents(db, target=target, organization_id=org_id, organization_ids=visible)
    return [_doc_out(d) for d in docs]


@router.get("/{document_id}", response_model=schemas.DocumentOut)
def get_document(document_id: uuid.UUID, user: CurrentUser = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    visible = _visible_org_ids(db, user)
    doc = doc_svc.get_document(db, document_id)  # NotFound -> 404
    if visible is not None and doc.organization_id not in visible:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")  # don't reveal other tenants' ids
    return _doc_out(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: uuid.UUID, user: CurrentUser = Depends(require_roles("developer"))):
    pipeline.delete_document(document_id, actor_id=user.id)  # require_manager re-checks in the service
    return Response(status_code=status.HTTP_204_NO_CONTENT)
