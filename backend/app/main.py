"""ECHO backend — FastAPI app factory."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from .config import EVIDENCE_DIR, SNAPSHOT_DIR, BASE_DIR
from .db import engine
from . import models  # noqa: F401  (register tables)
from .migrations import run_migrations
from .api.routes import router

run_migrations(engine)

app = FastAPI(title="ECHO — Physical World Memory and Intelligence Engine",
              version="0.2.0")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


@app.exception_handler(Exception)
async def unhandled_error(request, exc):
    """Phase 16: never return a bare 500 stack trace — always JSON the UI can show."""
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=500, content={
        "error": "internal_error",
        "detail": f"{type(exc).__name__}: {exc}",
        "hint": "Check /api/system/status for component health.",
    })

app.include_router(router)
app.mount("/evidence", StaticFiles(directory=EVIDENCE_DIR), name="evidence")
app.mount("/snapshots", StaticFiles(directory=SNAPSHOT_DIR), name="snapshots")

# serve the built React dashboard if present (frontend/webdist)
_web = BASE_DIR / "frontend" / "webdist"
if _web.exists():
    app.mount("/assets", StaticFiles(directory=_web / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(_web / "index.html")
