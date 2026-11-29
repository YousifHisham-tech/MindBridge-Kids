import os
from pathlib import Path
import sys

os.environ["ENVIRONMENT"] = "test"
os.environ["DATABASE_URL"] = "sqlite:///./mindbridge-test.sqlite3"
os.environ["JWT_SECRET_KEY"] = "test-only-secret-key-long-enough-for-tests-123456"
os.environ["BOOTSTRAP_SPECIALIST_EMAIL"] = ""
os.environ["BOOTSTRAP_SPECIALIST_PASSWORD"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import Base, get_db
from app.main import app

engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
TestingSession = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@pytest.fixture
def client():
    Base.metadata.create_all(engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(engine)


@pytest.fixture
def caregiver(client):
    response = client.post("/api/v1/auth/register", json={
        "email": "caregiver@example.com", "password": "correct horse battery staple"
    })
    assert response.status_code == 201
    body = response.json()
    return {"client": client, "headers": {"Authorization": f"Bearer {body['access_token']}"}, "body": body}
