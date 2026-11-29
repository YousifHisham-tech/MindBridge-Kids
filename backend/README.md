# MindBridge Kids backend

**Owner:** M3.

FastAPI service for caregiver authentication, pseudonymous child profiles, consent, activity sessions, approved scenarios, offline content packs, minimal idempotent progress events, caregiver/specialist progress views, and specialist scenario review. In development, OpenAPI is served at `/docs` and `/openapi.json`; both are disabled in production.

The API is a gateway and boundary enforcer; it should route requests through structured input adapters, context management, a deterministic activity engine, constrained LLM/RAG, and an independent safety gate. The activity engine—not an LLM agent—owns sequence, permissions, completion criteria, supported vocabulary, and offline scripted fallback. Record only necessary pseudonymous task events; use idempotent event IDs for sync. Caregiver/specialist reads need role checks and audit events. Raw child audio/video is not stored by default; optional sign recognition sends landmarks only if a separately reviewed need exists.

## Local development

```powershell
cd backend
Copy-Item .env.example .env
docker compose up -d db
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload
```

The ignored local `.env` uses a local PostgreSQL service; `docker compose up -d db` binds Postgres only to loopback. For a lightweight local-only run, override `DATABASE_URL` with a SQLite URL. Run `alembic upgrade head` after installing dependencies and before starting the API. Set `ALLOWED_HOSTS` and `ALLOWED_ORIGINS` to exact deployment values. Production requires PostgreSQL TLS, an explicit host/origin allowlist, a random `JWT_SECRET_KEY` of at least 32 bytes, `ENVIRONMENT=production`, and managed secrets. Configure bootstrap specialist credentials through a protected secret store. Registration creates caregiver accounts only.

## API surface

- `POST /api/v1/auth/register|login|refresh|logout`
- `POST|GET /api/v1/children`; `POST /api/v1/consent`; grant/revoke specialist access under `/children/{id}/specialists/{specialist_id}`
- `POST /api/v1/sessions`, message and activity-result routes, and session end
- `GET /api/v1/scenarios`; `GET /api/v1/content/packs/latest`
- Caregiver/specialist authorized progress at `/api/v1/care/progress/{child_id}`
- Specialist-only scenario submit/approve/feedback and content-pack publication under `/api/v1/review`
- `DELETE /api/v1/users/me/data` hard-deletes a caregiver account and associated child/session/event records

Messages are ephemeral and never persisted. The initial response engine uses approved scripted responses only; it does not call an LLM. Specialist access requires explicit caregiver consent and can be revoked. Raw media and child free text are not stored.

## Limitations before deployment

Compose is for local integration only, not a production deployment. A production deployment still requires an HTTPS reverse proxy with rate limiting, managed secrets, backups, monitoring and a security review. This software alone does not establish operational controls or make a child-facing pilot ready. Specialist invitation/approval controls, retention jobs, deletion audit policy, content provenance records, race-safe event idempotency and privacy/ethics review remain deployment gates. No legal, ethics, clinical or app-store approval is implied.
