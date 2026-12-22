"""
Industry compliance rules (Nepal context), loaded from `resources/rules/*.json`.

`INDUSTRY_MANDATORY_RULES` keeps the shape the Rule Generator expects:
    {"<industry type>": {"acts": [<act name>, ...], "mandates": [<mandatory inclusion>, ...]}}
"""
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

from kanun_mitra.config.settings import RULES_DIR

ORGANIZATION_RULES_FILE = RULES_DIR / "organization_mandatory_rules.json"
GENERAL_RULES_FILE = RULES_DIR / "mandatory_rules.json"


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        logging.error(f"Rules file not found: {path}")
    except json.JSONDecodeError as e:
        logging.error(f"Invalid JSON in rules file {path}: {e}")
    return {}


@lru_cache(maxsize=1)
def load_industry_rules(path: Path = ORGANIZATION_RULES_FILE) -> Dict[str, Dict[str, list]]:
    """Return industry-specific rules as {industry: {"acts": [...], "mandates": [...]}}."""
    data = _read_json(path)
    org_types = data.get("industry_specific_compliance_nepal", {}).get("organization_types", [])

    rules: Dict[str, Dict[str, list]] = {}
    for org in org_types:
        industry = org.get("type")
        if not industry:
            continue
        acts = org.get("mandatory_acts", [])
        rules[industry] = {
            "acts": [a.get("act_name", "") for a in acts if a.get("act_name")],
            "mandates": [m for a in acts for m in a.get("mandatory_inclusions", [])],
            "regulatory_bodies": org.get("regulatory_bodies", []),
        }
    return rules


@lru_cache(maxsize=1)
def load_general_framework(path: Path = GENERAL_RULES_FILE) -> Dict[str, Any]:
    """Return the organization-wide (all industries) compliance framework.

    Not yet used by rule generation; available for future wiring.
    """
    return _read_json(path).get("organization_compliance_framework_nepal", {})


# Industry Specific Mandatory Rules (Nepal Context)
INDUSTRY_MANDATORY_RULES = load_industry_rules()
