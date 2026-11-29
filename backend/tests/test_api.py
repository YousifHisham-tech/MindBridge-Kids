def test_health_and_openapi(client):
    assert client.get("/health").status_code == 200
    spec = client.get("/openapi.json").json()
    assert "/api/v1/auth/login" in spec["paths"]
    assert "/api/v1/sessions/{session_id}/activity-result" in spec["paths"]


def test_auth_refresh_rotation_and_logout(caregiver):
    client = caregiver["client"]
    refresh = caregiver["body"]["refresh_token"]
    rotated = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh})
    assert rotated.status_code == 200
    replay = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh})
    assert replay.status_code == 401
    headers = {"Authorization": f"Bearer {rotated.json()['access_token']}"}
    assert client.post("/api/v1/auth/logout", json={"refresh_token": rotated.json()["refresh_token"]},
                       headers=headers).status_code == 204


def test_consent_required_and_offline_event_is_idempotent(caregiver):
    client, headers = caregiver["client"], caregiver["headers"]
    child = client.post("/api/v1/children", json={"pseudonym": "Bluebird", "age_band": "6-8"},
                        headers=headers)
    assert child.status_code == 201
    child_id = child.json()["id"]
    denied = client.post("/api/v1/sessions", json={"child_id": child_id, "goal": "ask_for_help"},
                         headers=headers)
    assert denied.status_code == 403
    consent = client.post("/api/v1/consent", json={"child_id": child_id, "purpose": "practice_activities",
        "version": "v1", "granted": True}, headers=headers)
    assert consent.status_code == 201
    session = client.post("/api/v1/sessions", json={"child_id": child_id, "goal": "ask_for_help"},
                          headers=headers)
    assert session.status_code == 201
    event = {"event_id": "event-0001", "modality": "aac", "outcome": "completed",
             "retries": 0, "occurred_at": "2026-11-29T10:00:00Z"}
    first = client.post(f"/api/v1/sessions/{session.json()['id']}/activity-result", json=event, headers=headers)
    again = client.post(f"/api/v1/sessions/{session.json()['id']}/activity-result", json=event, headers=headers)
    assert first.json() == {"accepted": True, "duplicate": False}
    assert again.json() == {"accepted": True, "duplicate": True}


def test_account_access_is_required(client):
    assert client.get("/api/v1/children").status_code == 401
