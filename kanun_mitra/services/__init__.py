"""
Framework-agnostic business logic.

Every function takes a SQLAlchemy `Session` plus plain arguments and returns plain data
(dataclasses / dicts). No Streamlit imports: the same functions back the Streamlit pages
today and FastAPI routers later (see docs/FASTAPI_MIGRATION_PLAN.md).
"""
