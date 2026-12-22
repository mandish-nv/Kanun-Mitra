import pytest
from sqlalchemy.exc import IntegrityError

from kanun_mitra.db.models import MemberRole, OrganizationMember, UserRole
from kanun_mitra.services import audit as audit_svc
from kanun_mitra.services import organizations as org_svc
from kanun_mitra.services import users as user_svc
from kanun_mitra.services.errors import Conflict, PermissionDenied, ValidationError


def test_create_and_authenticate(db):
    with db() as s:
        u = user_svc.create_user(s, "Alice", "password1", "admin")
    with db() as s:
        assert user_svc.authenticate(s, "alice", "password1").id == u.id  # case-insensitive username
        assert user_svc.authenticate(s, "alice", "nope") is None
        assert user_svc.authenticate(s, "ghost", "password1") is None
    with db() as s:
        actions = [e.action for e in audit_svc.list_events(s)]
    assert actions.count("auth.login") == 1 and actions.count("auth.login_failed") == 2
    assert "user.create" in actions


def test_duplicate_username_and_validation(db):
    with db() as s:
        user_svc.create_user(s, "bob", "password1", "user")
    with pytest.raises(Conflict), db() as s:
        user_svc.create_user(s, "BOB", "password2", "user")
    with pytest.raises(ValidationError), db() as s:
        user_svc.create_user(s, "carol", "short", "user")
    with pytest.raises(ValidationError), db() as s:
        user_svc.create_user(s, "x", "password1", "user")


def test_inactive_user_cannot_login(db):
    with db() as s:
        u = user_svc.create_user(s, "dave", "password1", "user")
        user_svc.set_active(s, u.id, False)
    with db() as s:
        assert user_svc.authenticate(s, "dave", "password1") is None


def test_cannot_demote_or_deactivate_self(db):
    with db() as s:
        dev = user_svc.create_user(s, "dev", "password1", "developer")
    with pytest.raises(PermissionDenied), db() as s:
        user_svc.set_role(s, dev.id, "user", actor_id=dev.id)
    with pytest.raises(PermissionDenied), db() as s:
        user_svc.set_active(s, dev.id, False, actor_id=dev.id)


def test_admin_owns_many_orgs_employee_one(db):
    with db() as s:
        admin = user_svc.create_user(s, "admin", "password1", "admin")
        emp = user_svc.create_user(s, "emp", "password1", "employee")
        a = org_svc.create_org(s, "Acme Ltd")
        b = org_svc.create_org(s, "Beta Bank")
        org_svc.add_owner(s, a.id, admin.id)
        org_svc.add_owner(s, b.id, admin.id)
        org_svc.set_employee_org(s, emp.id, a.id)
        org_svc.set_employee_org(s, emp.id, b.id)  # moves, doesn't add
    with db() as s:
        assert {o.name for o in org_svc.orgs_for_member(s, admin.id, MemberRole.OWNER)} == {"Acme Ltd", "Beta Bank"}
        assert [o.name for o in org_svc.orgs_for_member(s, emp.id, MemberRole.EMPLOYEE)] == ["Beta Bank"]


def test_database_rejects_second_employee_org(db):
    with db() as s:
        emp = user_svc.create_user(s, "emp", "password1", "employee")
        a = org_svc.create_org(s, "Org A")
        b = org_svc.create_org(s, "Org B")
        org_svc.set_employee_org(s, emp.id, a.id)
    with pytest.raises(IntegrityError), db() as s:
        s.add(OrganizationMember(organization_id=b.id, user_id=emp.id, member_role=MemberRole.EMPLOYEE))
        s.flush()


def test_membership_role_rules(db):
    with db() as s:
        user = user_svc.create_user(s, "plain", "password1", "user")
        org = org_svc.create_org(s, "Org")
    with pytest.raises(ValidationError), db() as s:
        org_svc.add_owner(s, org.id, user.id)
    with pytest.raises(ValidationError), db() as s:
        org_svc.set_employee_org(s, user.id, org.id)


def test_role_change_cleans_memberships(db):
    with db() as s:
        admin = user_svc.create_user(s, "admin", "password1", "admin")
        org = org_svc.create_org(s, "Org")
        org_svc.add_owner(s, org.id, admin.id)
        user_svc.set_role(s, admin.id, UserRole.EMPLOYEE)
    with db() as s:
        assert org_svc.list_members(s, org.id) == []


def test_org_name_unique_and_slug(db):
    with db() as s:
        org = org_svc.create_org(s, "Nepal Telecom & Co.")
        assert org.slug == "nepal-telecom-co"
    with pytest.raises(Conflict), db() as s:
        org_svc.create_org(s, "nepal telecom & co.")
