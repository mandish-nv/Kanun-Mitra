"""Developer dashboard: organizations, users & roles, memberships, documents and the audit log (via the API)."""
import json
from datetime import datetime

import streamlit as st

from kanun_mitra.ui import api_client
from kanun_mitra.ui.components import api_call, clear_org_caches, end_session, init_page

user_info = init_page("Developer Dashboard", page=__file__)

st.title("🛠️ Developer Dashboard")

ROLES = ["user", "employee", "admin", "developer"]

# ---- Flash messages survive the rerun that follows every change ----
if flash := st.session_state.pop("_dashboard_flash", None):
    st.success(flash)


def run_action(call, success_message: str) -> None:
    """Run an API call; show errors inline, or flash success and rerun."""
    try:
        call()
    except api_client.SessionExpired:
        end_session()
    except api_client.ApiError as e:
        st.error(e.detail)
        return
    clear_org_caches()
    st.session_state["_dashboard_flash"] = success_message
    st.rerun()


def _when(value) -> str:
    return datetime.fromisoformat(str(value)).strftime("%Y-%m-%d %H:%M") if value else "—"


all_orgs = api_call(api_client.get, "/admin/orgs")
all_users = api_call(api_client.get, "/admin/users")

org_label = {o["id"]: o["name"] + ("" if o["is_active"] else " (inactive)") for o in all_orgs}
user_label = {u["id"]: f"{u['username']} ({u['role']})" + ("" if u["is_active"] else " · inactive") for u in all_users}
admins = [u for u in all_users if u["role"] == "admin"]
employees = [u for u in all_users if u["role"] == "employee"]

tab_orgs, tab_users, tab_members, tab_docs, tab_audit = st.tabs(
    ["🏢 Organizations", "👤 Users & roles", "🔗 Memberships", "📄 Documents", "📜 Audit log"]
)

# ======================= Organizations =======================
with tab_orgs:
    with st.form("create_org", clear_on_submit=True):
        st.markdown("**Create organization**")
        new_org_name = st.text_input("Name", key="new_org_name")
        if st.form_submit_button("Create", type="primary"):
            run_action(lambda: api_client.post("/admin/orgs", {"name": new_org_name}),
                       f"Organization '{new_org_name}' created.")

    st.dataframe(
        [
            {
                "Name": o["name"],
                "Slug": o["slug"],
                "Active": o["is_active"],
                "Owners": ", ".join(m["username"] for m in o["members"] if m["member_role"] == "owner"),
                "Employees": sum(m["member_role"] == "employee" for m in o["members"]),
            }
            for o in all_orgs
        ],
        hide_index=True,
        use_container_width=True,
    )

    if all_orgs:
        st.markdown("**Edit organization**")
        org_id = st.selectbox("Organization", options=[o["id"] for o in all_orgs], format_func=org_label.get, key="edit_org")
        org = next(o for o in all_orgs if o["id"] == org_id)
        c1, c2 = st.columns([3, 1])
        new_name = c1.text_input("Rename", value=org["name"], key=f"rename_{org_id}")
        if c1.button("Save name", key=f"save_name_{org_id}"):
            run_action(lambda: api_client.patch(f"/admin/orgs/{org_id}", {"name": new_name}), "Organization renamed.")
        if c2.button("Deactivate" if org["is_active"] else "Activate", key=f"toggle_org_{org_id}"):
            run_action(lambda: api_client.patch(f"/admin/orgs/{org_id}", {"is_active": not org["is_active"]}),
                       f"Organization {'deactivated' if org['is_active'] else 'activated'}.")

        current_owner_ids = [m["user_id"] for m in org["members"] if m["member_role"] == "owner"]
        admin_ids = [u["id"] for u in admins]
        selected_owners = st.multiselect(
            "Owners (admin users; an admin may own several organizations)",
            options=admin_ids,
            default=[uid for uid in current_owner_ids if uid in admin_ids],
            format_func=user_label.get,
            key=f"owners_{org_id}",
        )
        if st.button("Save owners", key=f"save_owners_{org_id}"):
            run_action(lambda: api_client.put(f"/admin/orgs/{org_id}/owners", {"user_ids": selected_owners}),
                       "Owners updated.")

# ======================= Users & roles =======================
with tab_users:
    with st.form("create_user", clear_on_submit=True):
        st.markdown("**Create user**")
        c1, c2, c3 = st.columns(3)
        new_username = c1.text_input("Username")
        new_password = c2.text_input("Password", type="password", help="8-72 characters")
        new_role = c3.selectbox("Role", options=ROLES)
        if st.form_submit_button("Create", type="primary"):
            run_action(lambda: api_client.post("/admin/users", {"username": new_username, "password": new_password,
                                                                "role": new_role}),
                       f"User '{new_username}' created.")

    st.dataframe(
        [
            {"Username": u["username"], "Role": u["role"], "Active": u["is_active"], "Last login": _when(u["last_login_at"])}
            for u in all_users
        ],
        hide_index=True,
        use_container_width=True,
    )

    if all_users:
        st.markdown("**Edit user**")
        uid = st.selectbox("User", options=[u["id"] for u in all_users], format_func=user_label.get, key="edit_user")
        target_user = next(u for u in all_users if u["id"] == uid)
        c1, c2, c3 = st.columns(3)
        role_choice = c1.selectbox("Role", options=ROLES, index=ROLES.index(target_user["role"]), key=f"role_{uid}")
        if c1.button("Apply role", key=f"apply_role_{uid}", help="Memberships that don't fit the new role are removed."):
            run_action(lambda: api_client.patch(f"/admin/users/{uid}", {"role": role_choice}), "Role updated.")
        pw = c2.text_input("New password", type="password", key=f"pw_{uid}")
        if c2.button("Reset password", key=f"reset_pw_{uid}"):
            run_action(lambda: api_client.put(f"/admin/users/{uid}/password", {"password": pw}), "Password reset.")
        c3.write("")
        if c3.button("Deactivate" if target_user["is_active"] else "Activate", key=f"toggle_user_{uid}"):
            run_action(lambda: api_client.patch(f"/admin/users/{uid}", {"is_active": not target_user["is_active"]}),
                       f"User {'deactivated' if target_user['is_active'] else 'activated'}.")

# ======================= Memberships =======================
with tab_members:
    st.caption("Employees belong to exactly one organization. Owners are managed on the Organizations tab.")
    memberships = {m["user_id"]: m for m in api_call(api_client.get, "/admin/memberships")}
    st.dataframe(
        [{"Employee": m["username"], "Organization": m["organization_name"] or "— unassigned —"}
         for m in memberships.values()],
        hide_index=True,
        use_container_width=True,
    )
    if employees and all_orgs:
        emp_id = st.selectbox("Employee", options=[e["id"] for e in employees], format_func=user_label.get, key="member_emp")
        current = (memberships.get(emp_id) or {}).get("organization_id")
        org_options = [None, *[o["id"] for o in all_orgs]]
        org_choice = st.selectbox(
            "Organization",
            options=org_options,
            index=org_options.index(current) if current in org_options else 0,
            format_func=lambda o: "— unassigned —" if o is None else org_label[o],
            key=f"member_org_{emp_id}",
        )
        if st.button("Save membership", key=f"save_member_{emp_id}"):
            run_action(lambda: api_client.put(f"/admin/memberships/{emp_id}", {"organization_id": org_choice}),
                       "Membership updated.")
    elif not employees:
        st.info("No employee users yet. Create one on the Users & roles tab.")


# ======================= Documents =======================
@st.fragment
def documents_tab():
    c1, c2 = st.columns(2)
    target_filter = c1.selectbox("Target", options=[None, "legal", "organization"],
                                 format_func=lambda t: "All" if t is None else t, key="doc_target_filter")
    org_filter = c2.selectbox("Organization", options=[None, *[o["id"] for o in all_orgs]],
                              format_func=lambda o: "All" if o is None else org_label[o], key="doc_org_filter")
    docs = api_call(api_client.get, "/documents", target=target_filter, org_id=org_filter)
    st.dataframe(
        [
            {
                "File": d["filename"],
                "Target": d["target"],
                "Organization": d["organization_name"] or "—",
                "Status": d["status"],
                "Pages": d["page_count"],
                "Chunks": d["chunk_count"],
                "Uploaded by": d["uploaded_by"] or "—",
                "Uploaded": _when(d["created_at"]),
                "Error": d["error"] or "",
            }
            for d in docs
        ],
        hide_index=True,
        use_container_width=True,
    )
    if docs:
        doc_label = {d["id"]: f"{d['filename']} · {d['organization_name'] or d['target']} · {_when(d['created_at'])}"
                     for d in docs}
        doc_id = st.selectbox("Document", options=list(doc_label), format_func=doc_label.get, key="delete_doc")
        confirm = st.checkbox("I understand this removes the document's chunks from the knowledge base.",
                              key=f"confirm_{doc_id}")
        if st.button("Delete document", type="primary", disabled=not confirm, key=f"delete_{doc_id}"):
            run_action(lambda: api_client.delete(f"/documents/{doc_id}"), "Document deleted.")


# ======================= Audit log =======================
@st.fragment
def audit_tab():
    page_size = 50
    page_no = st.number_input("Page", min_value=1, value=1, step=1, key="audit_page")
    page = api_call(api_client.get, "/admin/audit", page=int(page_no), page_size=page_size)
    pages = max(1, -(-page["total"] // page_size))
    st.caption(f"{page['total']} events · page {page_no}/{pages}")
    st.dataframe(
        [
            {
                "When": datetime.fromisoformat(str(e["created_at"])).strftime("%Y-%m-%d %H:%M:%S"),
                "Actor": e["actor"] or "—",
                "Action": e["action"],
                "Target": f"{e['target_type']}:{e['target_id']}" if e["target_type"] else "",
                "Details": json.dumps(e["details"], ensure_ascii=False) if e["details"] else "",
            }
            for e in page["events"]
        ],
        hide_index=True,
        use_container_width=True,
    )


# Filters and paging in these tabs rerun only their own fragment, not the whole dashboard.
with tab_docs:
    documents_tab()
with tab_audit:
    audit_tab()
