import pytest

from kanun_mitra.db.models import AssistantKind, DocumentStatus, DocumentTarget
from kanun_mitra.services import chat as chat_svc
from kanun_mitra.services import documents as doc_svc
from kanun_mitra.services import organizations as org_svc
from kanun_mitra.services import rulebooks as rulebook_svc
from kanun_mitra.services import users as user_svc
from kanun_mitra.services.errors import Conflict, NotFound


@pytest.fixture
def people(db):
    with db() as s:
        u = user_svc.create_user(s, "dev", "password1", "developer")
        other = user_svc.create_user(s, "other", "password1", "user")
        org = org_svc.create_org(s, "Org")
    return u, other, org


def _register(s, user, *, target=DocumentTarget.LEGAL, org_id=None, sha="a" * 64, name="law.pdf"):
    return doc_svc.register_document(s, filename=name, content_sha256=sha, target=target, organization_id=org_id,
                                     collection_name="c", uploaded_by=user.id)


def test_document_dedupe_and_lifecycle(db, people):
    user, _, org = people
    with db() as s:
        doc_id = _register(s, user)
        doc_svc.mark_ready(s, doc_id, page_count=3, chunk_count=7)
    with pytest.raises(Conflict), db() as s:
        _register(s, user, name="copy.pdf")  # same content, same place
    with db() as s:
        _register(s, user, target=DocumentTarget.ORGANIZATION, org_id=org.id)  # same content, other place: ok
        doc_svc.mark_deleted(s, doc_id)
    with db() as s:
        _register(s, user)  # deleted content can be re-ingested
        docs = doc_svc.list_documents(s)
        assert {d.status for d in docs} == {DocumentStatus.PROCESSING}
        assert len(doc_svc.list_documents(s, include_deleted=True)) == 3


def test_document_target_org_consistency(db, people):
    from sqlalchemy.exc import IntegrityError

    user, _, org = people
    with pytest.raises(IntegrityError), db() as s:
        _register(s, user, target=DocumentTarget.LEGAL, org_id=org.id)


def test_chat_persistence_and_ownership(db, people):
    user, other, org = people
    with db() as s:
        chat = chat_svc.get_or_create_latest_session(s, user.id, AssistantKind.ORGANIZATION, org.id)
        for i in range(5):
            chat_svc.add_message(s, chat.id, user.id, "user", f"question {i}")
            chat_svc.add_message(s, chat.id, user.id, "assistant", f"answer {i}", sources=[{"page_number": i}], meta={"x": i})
    with db() as s:
        again = chat_svc.get_or_create_latest_session(s, user.id, AssistantKind.ORGANIZATION, org.id)
        assert again.id == chat.id and again.title == "question 0"
        last = chat_svc.get_messages(s, chat.id, user.id, last=3)
        assert [m["content"] for m in last] == ["answer 3", "question 4", "answer 4"]
        assert chat_svc.count_messages(s, chat.id) == 10
        # Legal chat and other users are separate
        assert chat_svc.get_or_create_latest_session(s, user.id, AssistantKind.LEGAL).id != chat.id
    with pytest.raises(NotFound), db() as s:
        chat_svc.get_messages(s, chat.id, other.id)


def test_rule_books(db, people):
    user, other, org = people
    with db() as s:
        book_id = rulebook_svc.save_rule_book(s, user_id=user.id, industry="IT", requirements="remote work",
                                              rules_md="# Rules", audit_md="ok", organization_id=org.id, llm_provider="ollama")
    with db() as s:
        books = rulebook_svc.list_rule_books(s, user.id)
        assert [b.organization_name for b in books] == ["Org"]
        assert rulebook_svc.get_rule_book(s, book_id, user.id)["rules"] == "# Rules"
    with pytest.raises(NotFound), db() as s:
        rulebook_svc.get_rule_book(s, book_id, other.id)


def test_stale_processing_row_does_not_block_reupload(db, people):
    from sqlalchemy import text

    user, _, _ = people
    with db() as s:
        doc_id = _register(s, user)
        # simulate a crash: the row stays 'processing' with no progress for an hour
        s.execute(text("UPDATE documents SET updated_at = now() - interval '1 hour' WHERE id = :i"), {"i": doc_id})
    with db() as s:
        new_id = _register(s, user)  # not a Conflict: the stale row is expired first
        assert doc_svc.get_document(s, doc_id).status == DocumentStatus.FAILED
        assert new_id != doc_id


def test_duplicate_message_mentions_in_progress(db, people):
    user, _, _ = people
    with db() as s:
        _register(s, user)
    with db() as s, pytest.raises(Conflict, match="currently being ingested"):
        _register(s, user)


def test_status_transitions_only_from_processing(db, people):
    user, _, _ = people
    with db() as s:
        doc_id = _register(s, user)
        doc_svc.mark_deleted(s, doc_id)
        assert doc_svc.mark_ready(s, doc_id, page_count=1, chunk_count=1) is False
        assert doc_svc.heartbeat(s, doc_id) is False
        assert doc_svc.get_document(s, doc_id).status == DocumentStatus.DELETED


def test_management_requires_active_developer(db, people):
    from kanun_mitra.services.errors import PermissionDenied

    dev, other, org = people
    with db() as s:
        admin = user_svc.create_user(s, "boss", "password1", "admin")
    for actor in (other.id, admin.id):
        with db() as s, pytest.raises(PermissionDenied):
            org_svc.create_org(s, "Nope", actor_id=actor)
        with db() as s, pytest.raises(PermissionDenied):
            user_svc.set_role(s, other.id, "developer", actor_id=actor)
        with db() as s, pytest.raises(PermissionDenied):
            org_svc.add_owner(s, org.id, admin.id, actor_id=actor)
    # a deactivated (or demoted) developer loses management rights immediately
    with db() as s:
        dev2 = user_svc.create_user(s, "dev2", "password1", "developer")
        user_svc.set_active(s, dev2.id, False, actor_id=dev.id)
    with db() as s, pytest.raises(PermissionDenied):
        org_svc.create_org(s, "Nope", actor_id=dev2.id)
    with db() as s:
        assert org_svc.create_org(s, "Yes", actor_id=dev.id).name == "Yes"


def test_role_change_audit_lists_removed_memberships(db, people):
    from kanun_mitra.services import audit as audit_svc

    dev, _, org = people
    with db() as s:
        admin = user_svc.create_user(s, "boss", "password1", "admin")
        org_svc.add_owner(s, org.id, admin.id)
        org_svc.remove_owner(s, org.id, dev.id)  # no-op: dev isn't an owner -> no audit event
        user_svc.set_role(s, admin.id, "user", actor_id=dev.id)
    with db() as s:
        events = audit_svc.list_events(s, limit=50)
    change = next(e for e in events if e.action == "user.role_change")
    assert change.details["removed_memberships"] == [{"organization_id": str(org.id), "member_role": "owner"}]
    assert not any(e.action == "org.owner_remove" for e in events)


def test_chat_and_rulebook_org_scope(db, people):
    from kanun_mitra.services.errors import PermissionDenied, ValidationError

    dev, other, org = people
    with db() as s:
        emp = user_svc.create_user(s, "emp", "password1", "employee")
        other_org = org_svc.create_org(s, "Other")
        org_svc.set_employee_org(s, emp.id, org.id)
    with db() as s:
        assert chat_svc.get_or_create_latest_session(s, emp.id, AssistantKind.ORGANIZATION, org.id)
    with db() as s, pytest.raises(PermissionDenied):
        chat_svc.create_session(s, emp.id, AssistantKind.ORGANIZATION, other_org.id)
    with db() as s, pytest.raises(ValidationError):
        chat_svc.create_session(s, emp.id, AssistantKind.ORGANIZATION, None)
    # moving the employee revokes access to the old org immediately (no cache at this layer)
    with db() as s:
        org_svc.set_employee_org(s, emp.id, other_org.id)
    with db() as s, pytest.raises(PermissionDenied):
        chat_svc.get_or_create_latest_session(s, emp.id, AssistantKind.ORGANIZATION, org.id)
    # rule books can only be filed under organizations the user may query
    with db() as s, pytest.raises(PermissionDenied):
        rulebook_svc.save_rule_book(s, user_id=other.id, industry="x", requirements="", rules_md="r",
                                    audit_md="a", organization_id=org.id)
    with db() as s:
        assert rulebook_svc.save_rule_book(s, user_id=dev.id, industry="x", requirements="", rules_md="r",
                                           audit_md="a", organization_id=org.id)
