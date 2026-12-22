"""Static reference data for the UI."""
from fastapi import APIRouter, Depends

from kanun_mitra.api import schemas
from kanun_mitra.api.deps import current_user
from kanun_mitra.config import settings
from kanun_mitra.config.industry_rules import INDUSTRY_MANDATORY_RULES

router = APIRouter(prefix="/meta", tags=["meta"], dependencies=[Depends(current_user)])


@router.get("/industries", response_model=list[str])
def industries():
    return list(INDUSTRY_MANDATORY_RULES.keys())


@router.get("/llm-providers", response_model=schemas.LLMProvidersOut)
def llm_providers():
    return schemas.LLMProvidersOut(default=settings.LLM_PROVIDER, options=list(settings.LLM_PROVIDERS))
