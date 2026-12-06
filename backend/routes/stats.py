from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from backend.config import Settings
from backend.dependencies import get_db, get_settings
from backend.schemas import StatsOut
from backend.services import stats_service

router = APIRouter(prefix="/stats", tags=["Statistics"])


@router.get("", response_model=StatsOut, summary="Dataset statistics (overall, or filtered by product/dataset)")
def stats(
    product_id: int | None = Query(None, gt=0),
    dataset_id: int | None = Query(None, gt=0),
    conn=Depends(get_db),
    settings: Settings = Depends(get_settings),
):
    return stats_service.get_stats(conn, product_id=product_id, dataset_id=dataset_id, settings=settings)
