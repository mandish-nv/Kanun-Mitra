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
