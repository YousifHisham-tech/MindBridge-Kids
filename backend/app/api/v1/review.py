from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.dependencies import require_roles
from app.models import AuditEvent, ReviewFeedback, Scenario, User
from app.schemas import ReviewIn, ScenarioIn, ScenarioOut

router = APIRouter(prefix="/review", tags=["specialist review"])


@router.get("/scenarios", response_model=list[ScenarioOut])
def list_review_queue(state: str = Query(default="pending", pattern="^(draft|pending|approved)$"),
                      user: User = Depends(require_roles("specialist")), db: Session = Depends(get_db)):
    return list(db.scalars(select(Scenario).where(Scenario.review_status == state).order_by(Scenario.id)))


@router.post("/scenarios", response_model=ScenarioOut, status_code=201)
def submit_scenario(body: ScenarioIn, user: User = Depends(require_roles("specialist")), db: Session = Depends(get_db)):
    old = db.get(Scenario, body.id)
    if old and old.review_status == "approved":
        raise HTTPException(409, "Approved scenarios are immutable; submit a new version ID")
    row = Scenario(**body.model_dump(), review_status="pending", reviewer_id=user.id,
                    version=(old.version + 1 if old else 1))
    db.merge(row); db.commit(); db.refresh(row)
    return row


@router.post("/scenarios/{scenario_id}/approve", response_model=ScenarioOut)
def approve_scenario(scenario_id: str, user: User = Depends(require_roles("specialist")), db: Session = Depends(get_db)):
    row = db.get(Scenario, scenario_id)
    if not row:
        raise HTTPException(404, "Scenario not found")
    row.review_status = "approved"; row.reviewer_id = user.id
    db.add(AuditEvent(actor_id=user.id, action="approve_scenario", target_id=row.id))
    db.commit(); db.refresh(row)
    return row


@router.post("/scenarios/{scenario_id}/feedback", status_code=201)
def feedback(scenario_id: str, body: ReviewIn, user: User = Depends(require_roles("specialist")), db: Session = Depends(get_db)):
    if not db.get(Scenario, scenario_id):
        raise HTTPException(404, "Scenario not found")
    row = ReviewFeedback(reviewer_id=user.id, scenario_id=scenario_id, rubric=body.rubric, note=body.note)
    db.add(row); db.commit()
    return {"id": row.id, "scenario_id": row.scenario_id, "created_at": row.created_at}
