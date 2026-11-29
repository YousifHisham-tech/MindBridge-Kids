from fastapi import APIRouter

from app.api.v1 import activities, auth, family, review

router = APIRouter()
router.include_router(auth.router)
router.include_router(family.router)
router.include_router(activities.router)
router.include_router(review.router)
