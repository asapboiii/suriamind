"""FastAPI application factory.

Run:  uvicorn suriamind.api.main:app --reload     (docs at http://localhost:8000/docs)
"""
import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from suriamind import __version__
from suriamind.api import auth
from suriamind.api.autopilot import autopilot
from suriamind.api.routes import agent, alerts, dashboard, health, optimize, vision
from suriamind.config import get_paths, get_settings
from suriamind.logging_config import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the autopilot (automatic decisions + Telegram alerts) with the server."""
    task = asyncio.create_task(autopilot.run_forever()) if get_settings().auto_alerts else None
    yield
    if task:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def create_app() -> FastAPI:
    setup_logging()
    get_paths().ensure()
    app = FastAPI(title="SuriaMind API", version=__version__, lifespan=lifespan)
    # Every request must come from the signed-in homeowner (see api/auth.py). The dashboard
    # is served by this same server, so no cross-origin (CORS) access is allowed.
    app.middleware("http")(auth.guard)
    app.include_router(auth.router)
    for module in (health, dashboard, optimize, vision, agent, alerts):
        app.include_router(module.router)
    frontend = get_paths().frontend
    if (frontend / "index.html").exists():
        app.mount("/app", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


app = create_app()
