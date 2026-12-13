from fastapi import APIRouter
from fastapi.responses import RedirectResponse

from suriamind.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/app/", status_code=303)


@router.get("/health")
def health():
    s = get_settings()
    return {"status": "ok", "llm_enabled": s.llm_enabled, "telegram_enabled": s.telegram_enabled}
