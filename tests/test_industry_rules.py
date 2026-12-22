import json

from kanun_mitra.config import industry_rules, settings

EXPECTED_INDUSTRIES = {
    "IT and Software Companies",
    "Banking and Financial Institutions (BFIs)",
    "NGOs and INGOs (Non-Profit)",
    "Healthcare and Hospitals",
    "Educational Institutions (Schools/Colleges)",
}


def test_industry_rules_shape():
    rules = industry_rules.INDUSTRY_MANDATORY_RULES
    assert set(rules) == EXPECTED_INDUSTRIES
    for info in rules.values():
        assert info["acts"] and all(isinstance(a, str) for a in info["acts"])
        assert info["mandates"] and all(isinstance(m, str) for m in info["mandates"])


def test_general_framework_loads():
    fw = industry_rules.load_general_framework()
    assert fw["mandatory_acts"]


def test_rule_files_have_no_citation_artifacts():
    for path in settings.RULES_DIR.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert "oaicite" not in text
        json.loads(text)
