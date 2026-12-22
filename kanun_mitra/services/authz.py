"""
Authorization rules: the single source of truth for who can see / do what.

Pages:      PAGE_ACCESS (page path -> roles)
Ingestion:  developer -> legal or any active org; admin -> only orgs they own; others -> nothing
Org query:  developer -> any active org; admin -> owned orgs; employee -> their one org; user -> none

Roles are always re-read from the database (see `effective_role`): a role cached in a session is
only a hint, so deactivation and demotion apply immediately.
"""
import uuid
from dataclasses import dataclass
from typing import Optional

from sqlalchemy.orm import Session

from kanun_mitra.db.models import DocumentTarget, MemberRole, UserRole
from kanun_mitra.services import organizations as org_svc
from kanun_mitra.services.guards import effective_role, require_manager  # noqa: F401 (re-exported)
from kanun_mitra.services.organizations import OrgInfo

ALL_ROLES = {r.value for r in UserRole}

# Ordered: drives sidebar navigation
PAGE_ACCESS: dict[str, tuple[str, set[str]]] = {
    "pages/Legal_Assistant.py": ("📜 Legal Assistant", ALL_ROLES),
    "pages/Organization_Assistant.py": ("🏢 Organization Assistant", {"employee", "admin", "developer"}),
    "pages/Document_Ingestion.py": ("📄 Document Ingestion", {"admin", "developer"}),
    "pages/Rule_Generator.py": ("⚙️ Rule Generator", {"admin", "developer"}),
    "pages/Developer_Dashboard.py": ("🛠️ Developer Dashboard", {"developer"}),
}


def allowed_pages(role: str) -> list[tuple[str, str]]:
    """[(page_path, label)] the role may open, in navigation order."""
    role = (role or "").lower()
    return [(path, label) for path, (label, roles) in PAGE_ACCESS.items() if role in roles]


def can_access_page(role: str, page_path: str) -> bool:
    entry = PAGE_ACCESS.get(page_path)
    return bool(entry) and (role or "").lower() in entry[1]


def can_manage(role: str) -> bool:
    """Developer dashboard: organizations, users, memberships, documents, audit log."""
    return (role or "").lower() == UserRole.DEVELOPER.value


@dataclass(frozen=True)
class IngestTarget:
    kind: DocumentTarget
    organization_id: Optional[uuid.UUID] = None

    def __post_init__(self):
        if (self.kind == DocumentTarget.ORGANIZATION) != (self.organization_id is not None):
            raise ValueError("An organization target needs an organization_id; a legal target must not have one.")


def queryable_orgs(session: Session, user_id: uuid.UUID, role: str = "") -> list[OrgInfo]:
    role = effective_role(session, user_id, role) or ""
    if role == UserRole.DEVELOPER.value:
        return org_svc.list_orgs(session)
    if role == UserRole.ADMIN.value:
        return org_svc.orgs_for_member(session, user_id, MemberRole.OWNER)
    if role == UserRole.EMPLOYEE.value:
        return org_svc.orgs_for_member(session, user_id, MemberRole.EMPLOYEE)
    return []


def can_query_org(session: Session, user_id: uuid.UUID, role: str, org_id: uuid.UUID) -> bool:
    """Uncached check against the database (role, activation, membership, org active)."""
    return any(o.id == org_id for o in queryable_orgs(session, user_id, role))


def ingest_targets(session: Session, user_id: uuid.UUID, role: str = "") -> tuple[bool, list[OrgInfo]]:
    """(can_ingest_legal, organizations the user may ingest into)."""
    role = effective_role(session, user_id, role) or ""
    if role == UserRole.DEVELOPER.value:
        return True, org_svc.list_orgs(session)
    if role == UserRole.ADMIN.value:
        return False, org_svc.orgs_for_member(session, user_id, MemberRole.OWNER)
    return False, []


def can_ingest(session: Session, user_id: uuid.UUID, role: str, target: IngestTarget) -> bool:
    legal_ok, orgs = ingest_targets(session, user_id, role)
    if target.kind == DocumentTarget.LEGAL:
        return legal_ok
    return any(o.id == target.organization_id for o in orgs)
