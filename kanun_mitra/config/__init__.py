"""
Configuration package.

Re-exports settings, prompts and industry rules so callers can keep using
`from kanun_mitra import config` and `config.<NAME>`.
"""
from kanun_mitra.config.settings import *  # noqa: F401,F403
from kanun_mitra.config.prompts import *  # noqa: F401,F403
from kanun_mitra.config.industry_rules import (  # noqa: F401
    INDUSTRY_MANDATORY_RULES,
    load_general_framework,
    load_industry_rules,
)
