"""
Kanun Mitra admin CLI.

    python -m kanun_mitra.cli init-db                      # apply database migrations (alembic upgrade head)
    python -m kanun_mitra.cli create-developer --username dev
    python -m kanun_mitra.cli seed-demo                    # demo users + "Default Organization"
    python -m kanun_mitra.cli migrate-qdrant-org --org default-organization
"""
import argparse
import getpass
import sys

from kanun_mitra.config import settings

DEMO_ORG_NAME = "Default Organization"
# Demo accounts (passwords now meet the 8-character minimum; user1's changed from "user123")
DEMO_USERS = [
    ("user1", "user1234", "user"),
    ("admin1", "admin123", "admin"),
    ("employee1", "employee123", "employee"),
    ("developer", "developer123", "developer"),
]


def cmd_init_db(_args) -> int:
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(settings.PROJECT_ROOT / "alembic.ini"))
    command.upgrade(cfg, "head")
    print("Database is up to date.")
    return 0


def _read_password(args) -> str:
    if args.password_stdin:
        return sys.stdin.readline().rstrip("\n")
    pw = getpass.getpass("Password: ")
    if pw != getpass.getpass("Repeat password: "):
        raise SystemExit("Passwords do not match.")
    return pw


def cmd_create_developer(args) -> int:
    from kanun_mitra.db import session_scope
    from kanun_mitra.services import users as user_svc
    from kanun_mitra.services.errors import ServiceError

    password = _read_password(args)
    try:
        with session_scope() as session:
            user = user_svc.create_user(session, args.username, password, "developer")
    except ServiceError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(f"Created developer '{user.username}'.")
    return 0


def cmd_seed_demo(_args) -> int:
    """Idempotently create the demo users and a default organization (admin1 owner, employee1 member)."""
    from kanun_mitra.db import session_scope
    from kanun_mitra.services import organizations as org_svc
    from kanun_mitra.services import users as user_svc
    from kanun_mitra.services.errors import Conflict, NotFound

    with session_scope() as session:
        existing = {u.username.lower(): u for u in user_svc.list_users(session)}
        ids = {}
        for username, password, role in DEMO_USERS:
            if username in existing:
                ids[username] = existing[username].id
                print(f"= user {username} exists")
            else:
                ids[username] = user_svc.create_user(session, username, password, role).id
                print(f"+ user {username} ({role})")
        try:
            org = org_svc.get_org_by_slug(session, org_svc.slugify(DEMO_ORG_NAME))
            print(f"= organization '{org.name}' exists")
        except NotFound:
            org = org_svc.create_org(session, DEMO_ORG_NAME)
            print(f"+ organization '{org.name}' (slug: {org.slug})")
        try:
            org_svc.add_owner(session, org.id, ids["admin1"])
            org_svc.set_employee_org(session, ids["employee1"], org.id)
        except Conflict as e:
            print(f"! {e}")
    print("Demo data ready. Change these passwords before any real deployment.")
    return 0


def cmd_migrate_qdrant_org(args) -> int:
    """Tag organization chunks that predate multi-tenancy with an organization_id (idempotent)."""
    from qdrant_client import QdrantClient, models

    from kanun_mitra.db import session_scope
    from kanun_mitra.ingestion.pipeline import ensure_payload_indexes
    from kanun_mitra.services import organizations as org_svc
    from kanun_mitra.services.errors import NotFound

    try:
        with session_scope() as session:
            org = org_svc.get_org_by_slug(session, args.org)
    except NotFound as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    client = QdrantClient(path=settings.QDRANT_PATH) if settings.QDRANT_PATH else QdrantClient(url=settings.QDRANT_URL)
    return migrate_org_points(client, settings.ORGANIZATION_COLLECTION_NAME, str(org.id), org.name,
                              ensure_indexes=ensure_payload_indexes, models=models)


def migrate_org_points(client, collection: str, org_id: str, org_name: str = "", *, ensure_indexes=None, models=None) -> int:
    if models is None:
        from qdrant_client import models
    if not client.collection_exists(collection_name=collection):
        print(f"Collection '{collection}' does not exist; nothing to migrate.")
        return 0
    untagged = models.Filter(must=[models.IsEmptyCondition(is_empty=models.PayloadField(key="organization_id"))])
    before = client.count(collection_name=collection, count_filter=untagged, exact=True).count
    if before:
        client.set_payload(
            collection_name=collection,
            payload={"organization_id": org_id},
            points=models.FilterSelector(filter=untagged),
            wait=True,
        )
    after = client.count(collection_name=collection, count_filter=untagged, exact=True).count
    if ensure_indexes:
        ensure_indexes(client, collection)
    print(f"Tagged {before - after} point(s) with organization '{org_name or org_id}'. Untagged remaining: {after}.")
    return 0 if after == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m kanun_mitra.cli", description="Kanun Mitra admin commands")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Apply database migrations").set_defaults(func=cmd_init_db)

    p = sub.add_parser("create-developer", help="Create a developer account")
    p.add_argument("--username", required=True)
    p.add_argument("--password-stdin", action="store_true", help="Read the password from stdin (for scripts)")
    p.set_defaults(func=cmd_create_developer)

    sub.add_parser("seed-demo", help="Create demo users and a default organization").set_defaults(func=cmd_seed_demo)

    p = sub.add_parser("migrate-qdrant-org", help="Tag untagged organization chunks with an organization")
    p.add_argument("--org", required=True, help="Organization slug, e.g. default-organization")
    p.set_defaults(func=cmd_migrate_qdrant_org)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
