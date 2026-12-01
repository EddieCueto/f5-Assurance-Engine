import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from . import logs
from .api import router
from .api_assurance import router as assurance_router
from .api_llm import router as llm_router

logs.setup()
req_log = logging.getLogger("app.request")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    from . import bootstrap

    bootstrap.start()  # re-evaluate DATA_DIR from scratch on every start, then watch for changes
    yield


app = FastAPI(
    title="Text Data Processing Engine",
    version="1.0.0",
    lifespan=lifespan,
    description="Ingests CSV/JSON/PDF into time- and intensity-aware text documents (Qdrant) and assesses them "
    "against the requirements of the policy in force (verdicts, coverage, exceptions, assessment records).",
)
app.include_router(router)
app.include_router(assurance_router)
app.include_router(llm_router)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """One structured line per request (replaces uvicorn's text access log)."""
    t0 = time.perf_counter()
    resp = await call_next(request)
    if request.url.path != "/health":  # polled every few seconds by the health check and the UI
        req_log.info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": resp.status_code,
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            },
        )
    return resp
