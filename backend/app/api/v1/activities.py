import hashlib
import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.dependencies import current_user
from app.models import ActivitySession, ContentPack, Scenario, User
from app.schemas import MessageIn, MessageOut, ScenarioOut
from app.services.activity import choose_response

router = APIRouter(tags=["activities"])


@router.get("/scenarios", response_model=list[ScenarioOut])
def list_scenarios(age_band: str | None = None, goal: str | None = None, db: Session = Depends(get_db)):
    query = select(Scenario).where(Scenario.review_status == "approved")
    if age_band:
        query = query.where(Scenario.age_band == age_band)
    if goal:
        query = query.where(Scenario.skill_goal == goal)
    return list(db.scalars(query.order_by(Scenario.id)))


@router.post("/sessions/{session_id}/message", response_model=MessageOut)
def message(session_id: str, body: MessageIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    session = db.get(ActivitySession, session_id)
    if not session or session.caregiver_id != user.id or session.ended_at:
        raise HTTPException(404, "Active session not found")
    # Message text is ephemeral: never store it or write it to logs.
    if not body.text.strip():
        raise HTTPException(422, "Message cannot be blank")
    scenario = db.get(Scenario, body.scenario_id) if body.scenario_id else db.scalar(select(Scenario).where(
        Scenario.skill_goal == session.goal, Scenario.review_status == "approved").limit(1))
    if not scenario or scenario.review_status != "approved" or scenario.skill_goal != session.goal:
        return MessageOut(response="Let's choose a way to say that together.", needs_clarification=True,
                          source_scenario_id=None)
    response, clarify = choose_response(scenario, body.intent, body.confidence)
    return MessageOut(response=response, needs_clarification=clarify, source_scenario_id=scenario.id)


@router.get("/content/packs/latest")
def latest_pack(db: Session = Depends(get_db)):
    pack = db.scalar(select(ContentPack).order_by(ContentPack.published_at.desc()).limit(1))
    if not pack:
        raise HTTPException(404, "No content pack published")
    return {"version": pack.version, "checksum": pack.checksum,
            "published_at": pack.published_at, "payload": pack.payload}


@router.post("/review/content-packs", tags=["specialist review"], status_code=201)
def publish_content_pack(version: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    if user.role != "specialist":
        raise HTTPException(403, "Insufficient role")
    if db.scalar(select(ContentPack).where(ContentPack.version == version)):
        raise HTTPException(409, "Content pack version already exists")
    scenarios = list(db.scalars(select(Scenario).where(Scenario.review_status == "approved").order_by(Scenario.id)))
    payload = {"scenarios": [{"id": s.id, "age_band": s.age_band, "skill_goal": s.skill_goal,
        "prompt": s.prompt, "acceptable_intents": s.acceptable_intents, "hint": s.hint,
        "scripted_responses": s.scripted_responses, "version": s.version} for s in scenarios]}
    if not scenarios:
        raise HTTPException(409, "No approved scenarios to publish")
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    pack = ContentPack(version=version, checksum=hashlib.sha256(canonical.encode()).hexdigest(),
                       payload=payload, published_by=user.id)
    db.add(pack); db.commit()
    return {"version": pack.version, "checksum": pack.checksum,
            "scenario_count": len(scenarios), "published_at": pack.published_at}
