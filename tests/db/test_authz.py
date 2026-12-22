import uuid

import pytest

from kanun_mitra.db.models import DocumentTarget
from kanun_mitra.services import authz
from kanun_mitra.services import organizations as org_svc
from kanun_mitra.services.authz import IngestTarget

PAGES = {
    "pages/Legal_Assistant.py": {"user", "employee", "admin", "developer"},
    "pages/Organization_Assistant.py": {"employee", "admin", "developer"},
    "pages/Document_Ingestion.py": {"admin", "developer"},
    "pages/Rule_Generator.py": {"admin", "developer"},
    "pages/Developer_Dashboard.py": {"developer"},
}


@pytest.mark.parametrize("role", ["user", "employee", "admin", "developer"])
def test_page_matrix(role):
    for page, roles in PAGES.items():
        assert authz.can_access_page(role, page) == (role in roles), (role, page)
    assert [p for p, _ in authz.allowed_pages(role)] == [p for p, r in PAGES.items() if role in r]
    assert not authz.can_access_page(role, "pages/Unknown.py")


def test_ingest_target_validation():
    with pytest.raises(ValueError):
        IngestTarget(DocumentTarget.ORGANIZATION)
    with pytest.raises(ValueError):
        IngestTarget(DocumentTarget.LEGAL, uuid.uuid4())


def test_ingest_and_query_scopes(seeded, db):
    with db() as s:
        default = org_svc.get_org_by_slug(s, "default-organization")
        other = org_svc.create_org(s, "Other Org")
        inactive = org_svc.create_org(s, "Old Org")
        org_svc.set_org_active(s, inactive.id, False)

    legal = IngestTarget(DocumentTarget.LEGAL)
    to_default = IngestTarget(DocumentTarget.ORGANIZATION, default.id)
    to_other = IngestTarget(DocumentTarget.ORGANIZATION, other.id)
    to_inactive = IngestTarget(DocumentTarget.ORGANIZATION, inactive.id)

    def uid(name):
        return uuid.UUID(seeded[name]["id"])

    with db() as s:
        # developer: legal + any active org
        assert authz.can_ingest(s, uid("developer"), "developer", legal)
        assert authz.can_ingest(s, uid("developer"), "developer", to_other)
        assert not authz.can_ingest(s, uid("developer"), "developer", to_inactive)
        # admin: only owned orgs, never legal
        assert authz.can_ingest(s, uid("admin1"), "admin", to_default)
        assert not authz.can_ingest(s, uid("admin1"), "admin", to_other)
        assert not authz.can_ingest(s, uid("admin1"), "admin", legal)
        # employee/user: nothing
        for name, role in [("employee1", "employee"), ("user1", "user")]:
            assert not any(authz.can_ingest(s, uid(name), role, t) for t in (legal, to_default))

        assert {o.name for o in authz.queryable_orgs(s, uid("developer"), "developer")} == {"Default Organization", "Other Org"}
        assert [o.name for o in authz.queryable_orgs(s, uid("admin1"), "admin")] == ["Default Organization"]
        assert [o.name for o in authz.queryable_orgs(s, uid("employee1"), "employee")] == ["Default Organization"]
        assert authz.queryable_orgs(s, uid("user1"), "user") == []
        assert not authz.can_query_org(s, uid("employee1"), "employee", other.id)
