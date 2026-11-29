from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.dependencies import current_user, require_roles
from app.models import (ActivitySession, AuditEvent, ChildProfile, ConsentRecord, InteractionEvent,
                        SpecialistAccess, User, now_utc)
from app.schemas import ChildCreate, ChildOut, ConsentIn, EventIn, SessionCreate, SessionOut

router = APIRouter(tags=["caregiver"])


@router.post("/children", response_model=ChildOut, status_code=201)
def create_child(body: ChildCreate, user: User = Depends(require_roles("caregiver")), db: Session = Depends(get_db)):
    child = ChildProfile(caregiver_id=user.id, pseudonym=body.pseudonym, age_band=body.age_band)
    db.add(child); db.commit(); db.refresh(child)
    return child


@router.get("/children", response_model=list[ChildOut])
def children(user: User = Depends(require_roles("caregiver")), db: Session = Depends(get_db)):
    return list(db.scalars(select(ChildProfile).where(ChildProfile.caregiver_id == user.id)))


@router.post("/consent", status_code=201)
def consent(body: ConsentIn, user: User = Depends(require_roles("caregiver")), db: Session = Depends(get_db)):
    child = db.get(ChildProfile, body.child_id)
    if not child or child.caregiver_id != user.id:
        raise HTTPException(404, "Child profile not found")
    row = ConsentRecord(caregiver_id=user.id, child_id=child.id, purpose=body.purpose,
                        version=body.version, granted=body.granted)
    db.add(row); db.commit()
    return {"id": row.id, "purpose": row.purpose, "granted": row.granted,
            "version": row.version, "recorded_at": row.recorded_at}


@router.post("/children/{child_id}/specialists/{specialist_id}", status_code=201)
def grant_specialist(child_id: str, specialist_id: str, user: User = Depends(require_roles("caregiver")),
                     db: Session = Depends(get_db)):
    child = db.get(ChildProfile, child_id)
    specialist = db.get(User, specialist_id)
    consent = db.scalar(select(ConsentRecord).where(ConsentRecord.child_id == child_id,
        ConsentRecord.purpose == "specialist_review").order_by(ConsentRecord.recorded_at.desc()))
    if not child or child.caregiver_id != user.id or not specialist or specialist.role != "specialist":
        raise HTTPException(404, "Child or specialist not found")
    if not consent or not consent.granted:
        raise HTTPException(403, "Caregiver consent for specialist review is required")
    access = SpecialistAccess(specialist_id=specialist_id, child_id=child_id, granted_by=user.id)
    db.add(access); db.commit()
    return {"granted": True, "child_id": child_id, "specialist_id": specialist_id}


@router.delete("/children/{child_id}/specialists/{specialist_id}", status_code=204)
def revoke_specialist(child_id: str, specialist_id: str, user: User = Depends(require_roles("caregiver")),
                      db: Session = Depends(get_db)):
    child = db.get(ChildProfile, child_id)
    if not child or child.caregiver_id != user.id:
        raise HTTPException(404, "Child profile not found")
    access = db.scalar(select(SpecialistAccess).where(SpecialistAccess.child_id == child_id,
        SpecialistAccess.specialist_id == specialist_id, SpecialistAccess.revoked_at.is_(None)))
    if access:
        access.revoked_at = now_utc()
        db.commit()


@router.post("/sessions", response_model=SessionOut, status_code=201)
def start_session(body: SessionCreate, user: User = Depends(require_roles("caregiver")), db: Session = Depends(get_db)):
    child = db.get(ChildProfile, body.child_id)
    if not child or child.caregiver_id != user.id:
        raise HTTPException(404, "Child profile not found")
    consent = db.scalar(select(ConsentRecord).where(ConsentRecord.child_id == child.id,
        ConsentRecord.purpose == "practice_activities")
        .order_by(ConsentRecord.recorded_at.desc()))
    if not consent or not consent.granted:
        raise HTTPException(403, "Caregiver consent for practice activities is required")
    row = ActivitySession(child_id=child.id, caregiver_id=user.id, goal=body.goal)
    db.add(row); db.commit(); db.refresh(row)
    return row


@router.post("/sessions/{session_id}/activity-result", status_code=202)
def activity_result(session_id: str, body: EventIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    session = db.get(ActivitySession, session_id)
    if not session or session.caregiver_id != user.id or session.ended_at:
        raise HTTPException(404, "Session not found")
    existing = db.scalar(select(InteractionEvent).where(InteractionEvent.event_id == body.event_id))
    if existing:
        if existing.session_id != session_id:
            raise HTTPException(409, "Event ID already used")
        return {"accepted": True, "duplicate": True}
    if body.scenario_id:
        from app.models import Scenario
        scenario = db.get(Scenario, body.scenario_id)
        if not scenario or scenario.review_status != "approved":
            raise HTTPException(422, "Scenario is not available")
    db.add(InteractionEvent(event_id=body.event_id, session_id=session_id, scenario_id=body.scenario_id,
        modality=body.modality, outcome=body.outcome, retries=body.retries, occurred_at=body.occurred_at))
    db.commit()
    return {"accepted": True, "duplicate": False}


@router.post("/sessions/{session_id}/end", response_model=SessionOut)
def end_session(session_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    row = db.get(ActivitySession, session_id)
    if not row or row.caregiver_id != user.id:
        raise HTTPException(404, "Session not found")
    row.ended_at = now_utc(); db.commit(); db.refresh(row)
    return row


@router.get("/care/progress/{child_id}")
def progress(child_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    child = db.get(ChildProfile, child_id)
    if not child:
        raise HTTPException(404, "Profile not found")
    if user.role == "caregiver" and child.caregiver_id != user.id:
        raise HTTPException(404, "Profile not found")
    if user.role == "specialist":
        access = db.scalar(select(SpecialistAccess).where(SpecialistAccess.specialist_id == user.id,
            SpecialistAccess.child_id == child.id, SpecialistAccess.revoked_at.is_(None)))
        latest_consent = db.scalar(select(ConsentRecord).where(ConsentRecord.child_id == child.id,
            ConsentRecord.purpose == "specialist_review").order_by(ConsentRecord.recorded_at.desc()))
        if not access or not latest_consent or not latest_consent.granted:
            raise HTTPException(404, "Profile not found")
    if user.role not in {"caregiver", "specialist"}:
        raise HTTPException(403, "Insufficient role")
    db.add(AuditEvent(actor_id=user.id, action="view_progress", target_id=child.id)); db.commit()
    rows = db.execute(select(InteractionEvent, ActivitySession.goal).join(ActivitySession)
        .where(ActivitySession.child_id == child.id)).all()
    result: dict[str, dict[str, int]] = {}
    for event, goal in rows:
        counters = result.setdefault(goal, {"completed": 0, "retries": 0, "help_requested": 0})
        if event.outcome in counters:
            counters[event.outcome] += 1
    return {"child_id": child.id, "skills_practiced": sorted(result), "task_outcomes": result}


@router.delete("/users/me/data", status_code=204)
def delete_data(user: User = Depends(require_roles("caregiver")), db: Session = Depends(get_db)):
    db.delete(user); db.commit()
    return Response(status_code=204)
