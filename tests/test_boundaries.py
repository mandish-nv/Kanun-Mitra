"""Architecture rules: the backend has no Streamlit; the UI has no backend (DB, services, models)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UI_FILES = [ROOT / "app.py", *sorted((ROOT / "pages").glob("*.py")), *sorted((ROOT / "kanun_mitra" / "ui").glob("*.py"))]
BACKEND_FILES = [p for p in (ROOT / "kanun_mitra").rglob("*.py") if "ui" not in p.relative_to(ROOT / "kanun_mitra").parts[:1]]
FORBIDDEN_IN_UI = ("kanun_mitra.db", "kanun_mitra.services", "kanun_mitra.rag", "kanun_mitra.retrieval",
                   "kanun_mitra.ingestion", "kanun_mitra.core", "kanun_mitra.llm", "kanun_mitra.api", "kanun_mitra.auth",
                   "sqlalchemy", "qdrant_client", "torch", "sentence_transformers", "fastembed")


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
            names.update(f"{node.module}.{a.name}" for a in node.names)
    return names


def test_backend_never_imports_streamlit():
    offenders = {str(p.relative_to(ROOT)): sorted(i for i in _imports(p) if i.split(".")[0] == "streamlit")
                 for p in BACKEND_FILES}
    assert not {k: v for k, v in offenders.items() if v}


def test_ui_only_talks_to_the_api():
    offenders = {}
    for p in UI_FILES:
        bad = sorted(i for i in _imports(p) if any(i == f or i.startswith(f + ".") for f in FORBIDDEN_IN_UI))
        if bad:
            offenders[str(p.relative_to(ROOT))] = bad
    assert not offenders


def test_import_scanner_sees_imports():
    """Guard against the checks above passing vacuously."""
    assert "sqlalchemy.orm" in _imports(ROOT / "kanun_mitra" / "api" / "deps.py")
    assert "streamlit" in _imports(ROOT / "kanun_mitra" / "ui" / "components.py")
    assert len(UI_FILES) >= 8 and len(BACKEND_FILES) >= 30
