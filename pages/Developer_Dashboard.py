"""Developer dashboard: organizations, users & roles, memberships, documents and the audit log."""
import json
import uuid

import streamlit as st

from kanun_mitra.db import session_scope
from kanun_mitra.db.models import DocumentTarget, MemberRole, UserRole
from kanun_mitra.ingestion.pipeline import delete_document
from kanun_mitra.services import audit as audit_svc
from kanun_mitra.services import documents as doc_svc
from kanun_mitra.services import organizations as org_svc
from kanun_mitra.services import users as user_svc
from kanun_mitra.services.errors import ServiceError
from kanun_mitra.ui.components import clear_org_caches, init_page

user_info = init_page("Developer Dashboard", page=__file__)
actor_id = uuid.UUID(user_info["id"])

st.title("🛠️ Developer Dashboard")

# ---- Flash messages survive the rerun that follows every change ----
if flash := st.session_state.pop("_dashboard_flash", None):
    st.success(flash)


def run_action(action, success_message: str) -> None:
    """Run a service call in one transaction; show errors inline, or flash success and rerun."""
    try:
        with session_scope() as session:
            action(session)
    except ServiceError as e:
        st.error(str(e))
        return
    except Exception as e:  # unexpected (e.g. DB constraint)
        st.error(f"{type(e).__name__}: {e}")
        return
    clear_org_caches()
    st.session_state["_dashboard_flash"] = success_message
    st.rerun()


with session_scope() as session:
    all_orgs = org_svc.list_orgs(session, include_inactive=True)
    all_users = user_svc.list_users(session)
    owners_by_org = {o.id: [m for m in org_svc.list_members(session, o.id)] for o in all_orgs}

org_label = {o.id: o.name + ("" if o.is_active else " (inactive)") for o in all_orgs}
user_label = {u.id: f"{u.username} ({u.role.value})" + ("" if u.is_active else " · inactive") for u in all_users}
admins = [u for u in all_users if u.role == UserRole.ADMIN]
employees = [u for u in all_users if u.role == UserRole.EMPLOYEE]

tab_orgs, tab_users, tab_members, tab_docs, tab_audit = st.tabs(
    ["🏢 Organizations", "👤 Users & roles", "🔗 Memberships", "📄 Documents", "📜 Audit log"]
)

# ======================= Organizations =======================
with tab_orgs:
    with st.form("create_org", clear_on_submit=True):
        st.markdown("**Create organization**")
        new_org_name = st.text_input("Name", key="new_org_name")
        if st.form_submit_button("Create", type="primary"):
            run_action(lambda s: org_svc.create_org(s, new_org_name, actor_id=actor_id), f"Organization '{new_org_name}' created.")

    st.dataframe(
        [
            {
                "Name": o.name,
                "Slug": o.slug,
                "Active": o.is_active,
                "Owners": ", ".join(m.username for m in owners_by_org[o.id] if m.member_role == MemberRole.OWNER),
                "Employees": sum(m.member_role == MemberRole.EMPLOYEE for m in owners_by_org[o.id]),
            }
            for o in all_orgs
        ],
        hide_index=True,
        use_container_width=True,
    )

    if all_orgs:
        st.markdown("**Edit organization**")
        org_id = st.selectbox("Organization", options=[o.id for o in all_orgs], format_func=org_label.get, key="edit_org")
        org = next(o for o in all_orgs if o.id == org_id)
        c1, c2 = st.columns([3, 1])
        new_name = c1.text_input("Rename", value=org.name, key=f"rename_{org_id}")
        if c1.button("Save name", key=f"save_name_{org_id}"):
            run_action(lambda s: org_svc.rename_org(s, org_id, new_name, actor_id=actor_id), "Organization renamed.")
        if c2.button("Deactivate" if org.is_active else "Activate", key=f"toggle_org_{org_id}"):
            run_action(lambda s: org_svc.set_org_active(s, org_id, not org.is_active, actor_id=actor_id),
                       f"Organization {'deactivated' if org.is_active else 'activated'}.")

        current_owner_ids = [m.user_id for m in owners_by_org[org_id] if m.member_role == MemberRole.OWNER]
        selected_owners = st.multiselect(
            "Owners (admin users; an admin may own several organizations)",
            options=[u.id for u in admins],
            default=[uid for uid in current_owner_ids if uid in {a.id for a in admins}],
            format_func=user_label.get,
            key=f"owners_{org_id}",
        )
        if st.button("Save owners", key=f"save_owners_{org_id}"):
            def _apply_owners(s):
                for uid in set(selected_owners) - set(current_owner_ids):
                    org_svc.add_owner(s, org_id, uid, actor_id=actor_id)
                for uid in set(current_owner_ids) - set(selected_owners):
                    org_svc.remove_owner(s, org_id, uid, actor_id=actor_id)
            run_action(_apply_owners, "Owners updated.")

# ======================= Users & roles =======================
with tab_users:
    with st.form("create_user", clear_on_submit=True):
        st.markdown("**Create user**")
        c1, c2, c3 = st.columns(3)
        new_username = c1.text_input("Username")
        new_password = c2.text_input("Password", type="password", help="8-72 characters")
        new_role = c3.selectbox("Role", options=[r.value for r in UserRole])
        if st.form_submit_button("Create", type="primary"):
            run_action(lambda s: user_svc.create_user(s, new_username, new_password, new_role, actor_id=actor_id),
                       f"User '{new_username}' created.")

    st.dataframe(
        [
            {
                "Username": u.username,
                "Role": u.role.value,
                "Active": u.is_active,
                "Last login": u.last_login_at.strftime("%Y-%m-%d %H:%M") if u.last_login_at else "—",
            }
            for u in all_users
        ],
        hide_index=True,
        use_container_width=True,
    )

    if all_users:
        st.markdown("**Edit user**")
        uid = st.selectbox("User", options=[u.id for u in all_users], format_func=user_label.get, key="edit_user")
        target_user = next(u for u in all_users if u.id == uid)
        c1, c2, c3 = st.columns(3)
        roles = [r.value for r in UserRole]
        role_choice = c1.selectbox("Role", options=roles, index=roles.index(target_user.role.value), key=f"role_{uid}")
        if c1.button("Apply role", key=f"apply_role_{uid}", help="Memberships that don't fit the new role are removed."):
            run_action(lambda s: user_svc.set_role(s, uid, role_choice, actor_id=actor_id), "Role updated.")
        pw = c2.text_input("New password", type="password", key=f"pw_{uid}")
        if c2.button("Reset password", key=f"reset_pw_{uid}"):
            run_action(lambda s: user_svc.reset_password(s, uid, pw, actor_id=actor_id), "Password reset.")
        c3.write("")
        if c3.button("Deactivate" if target_user.is_active else "Activate", key=f"toggle_user_{uid}"):
            run_action(lambda s: user_svc.set_active(s, uid, not target_user.is_active, actor_id=actor_id),
                       f"User {'deactivated' if target_user.is_active else 'activated'}.")

# ======================= Memberships =======================
with tab_members:
    st.caption("Employees belong to exactly one organization. Owners are managed on the Organizations tab.")
    with session_scope() as session:
        employee_org = {
            e.id: next(iter(org_svc.orgs_for_member(session, e.id, MemberRole.EMPLOYEE, active_only=False)), None)
            for e in employees
        }
    st.dataframe(
        [{"Employee": e.username, "Organization": employee_org[e.id].name if employee_org[e.id] else "— unassigned —"}
         for e in employees],
        hide_index=True,
        use_container_width=True,
    )
    if employees and all_orgs:
        emp_id = st.selectbox("Employee", options=[e.id for e in employees], format_func=user_label.get, key="member_emp")
        current = employee_org.get(emp_id)
        org_options = [None, *[o.id for o in all_orgs]]
        org_choice = st.selectbox(
            "Organization",
            options=org_options,
            index=org_options.index(current.id) if current else 0,
            format_func=lambda o: "— unassigned —" if o is None else org_label[o],
            key=f"member_org_{emp_id}",
        )
        if st.button("Save membership", key=f"save_member_{emp_id}"):
            run_action(lambda s: org_svc.set_employee_org(s, emp_id, org_choice, actor_id=actor_id), "Membership updated.")
    elif not employees:
        st.info("No employee users yet. Create one on the Users & roles tab.")

# ======================= Documents =======================
with tab_docs:
    c1, c2 = st.columns(2)
    target_filter = c1.selectbox("Target", options=[None, DocumentTarget.LEGAL, DocumentTarget.ORGANIZATION],
                                 format_func=lambda t: "All" if t is None else t.value)
    org_filter = c2.selectbox("Organization", options=[None, *[o.id for o in all_orgs]],
                              format_func=lambda o: "All" if o is None else org_label[o])
    with session_scope() as session:
        docs = doc_svc.list_documents(session, target=target_filter, organization_id=org_filter)
    st.dataframe(
        [
            {
                "File": d.filename,
                "Target": d.target.value,
                "Organization": d.organization_name or "—",
                "Status": d.status.value,
                "Pages": d.page_count,
                "Chunks": d.chunk_count,
                "Uploaded by": d.uploaded_by or "—",
                "Uploaded": d.created_at.strftime("%Y-%m-%d %H:%M"),
                "Error": d.error or "",
            }
            for d in docs
        ],
        hide_index=True,
        use_container_width=True,
    )
    if docs:
        doc_label = {d.id: f"{d.filename} · {d.organization_name or d.target.value} · {d.created_at:%Y-%m-%d}" for d in docs}
        doc_id = st.selectbox("Document", options=list(doc_label), format_func=doc_label.get, key="delete_doc")
        confirm = st.checkbox("I understand this removes the document's chunks from the knowledge base.", key=f"confirm_{doc_id}")
        if st.button("Delete document", type="primary", disabled=not confirm, key=f"delete_{doc_id}"):
            try:
                delete_document(doc_id, actor_id=actor_id)
            except Exception as e:
                st.error(f"Delete failed: {e}")
            else:
                st.session_state["_dashboard_flash"] = "Document deleted."
                st.rerun()

# ======================= Audit log =======================
with tab_audit:
    PAGE_SIZE = 50
    with session_scope() as session:
        total = audit_svc.count_events(session)
        pages = max(1, -(-total // PAGE_SIZE))
        page_no = st.number_input("Page", min_value=1, max_value=pages, value=1, step=1, key="audit_page")
        events = audit_svc.list_events(session, limit=PAGE_SIZE, offset=(page_no - 1) * PAGE_SIZE)
    st.caption(f"{total} events · page {page_no}/{pages}")
    st.dataframe(
        [
            {
                "When": e.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                "Actor": e.actor or "—",
                "Action": e.action,
                "Target": f"{e.target_type}:{e.target_id}" if e.target_type else "",
                "Details": json.dumps(e.details, ensure_ascii=False) if e.details else "",
            }
            for e in events
        ],
        hide_index=True,
        use_container_width=True,
    )
