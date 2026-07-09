from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

settings = get_settings()

app = FastAPI(
    title="Strategic Mentor API",
    description=(
        "Hybrid-retrieval mentor assistant inspired by a public figure's frameworks "
        "and communication style. Not an impersonation of the real person."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.get("/")
def root():
    return {
        "name": "Strategic Mentor API",
        "style_inspired_by": settings.style_figure,
        "disclaimer": "Style-inspired mentor assistant. Not the real person.",
        "docs": "/docs",
    }
