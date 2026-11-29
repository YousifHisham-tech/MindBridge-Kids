from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from sqlalchemy import text

from app.api.v1.router import router as api_router
from app.core.config import settings
from app.core.database import SessionLocal, engine
from app.core.security import hash_password
from app.models import User


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.bootstrap_specialist_email and settings.bootstrap_specialist_password:
        with SessionLocal() as db:
            email = settings.bootstrap_specialist_email.lower()
            if not db.query(User).filter_by(email=email).first():
                db.add(User(email=email, password_hash=hash_password(settings.bootstrap_specialist_password),
                            role="specialist"))
                db.commit()
    yield
    engine.dispose()


production = settings.environment == "production"
app = FastAPI(title="MindBridge Kids API", version="1.0.0", lifespan=lifespan,
              docs_url=None if production else "/docs",
              redoc_url=None if production else "/redoc",
              openapi_url=None if production else "/openapi.json",
              description="Communication practice API; not a diagnostic or therapeutic service.")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.hosts)
app.add_middleware(CORSMiddleware, allow_origins=settings.origins, allow_credentials=True,
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"])
app.include_router(api_router, prefix="/api/v1")


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    if not production and request.url.path in {"/docs", "/redoc", "/docs/oauth2-redirect"}:
        # FastAPI's development documentation UI loads its bundled assets from a CDN.
        # Production disables these documentation endpoints entirely.
        return response
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
    else:
        response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
    return response


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def homepage():
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MindBridge Kids API</title>
  <style>
    body { max-width: 760px; margin: 4rem auto; padding: 0 1.25rem; font: 16px/1.6 system-ui, sans-serif; color: #19324a; }
    h1 { margin-bottom: .25rem; color: #176b68; }
    .links { display: flex; flex-wrap: wrap; gap: .75rem; margin: 1.5rem 0; }
    a { color: #075eaa; }
    .links a { padding: .65rem .9rem; border: 1px solid #a8c7d8; border-radius: .5rem; text-decoration: none; }
    code { background: #eef4f7; padding: .15rem .35rem; border-radius: .25rem; }
  </style>
</head>
<body>
  <h1>MindBridge Kids API</h1>
  <p>The backend is running. Use the interactive API reference to explore and try endpoints.</p>
  <nav class="links" aria-label="API links">
    <a href="/docs">Interactive API docs</a>
    <a href="/redoc">ReDoc reference</a>
    <a href="/health">Health check</a>
    <a href="/openapi.json">OpenAPI schema</a>
  </nav>
  <p>Version <code>1.0.0</code> · API routes are under <code>/api/v1</code>.</p>
  <p>This service supports communication practice and is not a diagnostic or therapeutic service.</p>
</body>
</html>"""


@app.get("/health")
def health():
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return {"status": "ok"}
