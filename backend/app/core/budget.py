"""Daily spend per organisation, and the budget alarm.

Spend is the `cost_usd` of the query log: answer, query rewriting, conversation summaries and
hosted reranking. A day is a UTC calendar day. With DAILY_BUDGET_USD set, the first question
asked after an organisation's spend reaches it raises the alarm once per day (a warning log, a
`rag_budget_alarms` count and an audit entry); with BUDGET_ACTION=block, questions are then
refused until the next day. The check runs before an answer, so the answer that crosses the
line still completes: the budget can be exceeded by at most one answer per concurrent request.
"""

import uuid
from datetime import UTC, date, datetime, time

import structlog
from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.audit import audit
from app.core.config import Settings
from app.core.errors import AppError
from app.core.metrics import BUDGET_ALARMS
from app.db.models import QueryLog

log = structlog.get_logger(__name__)

_alarmed: set[tuple[uuid.UUID, date]] = set()  # per process: one alarm per organisation a day


def start_of_day(day: date | None = None) -> datetime:
    return datetime.combine(day or datetime.now(UTC).date(), time.min, tzinfo=UTC)


async def spent_since(db: AsyncSession, tenant_id: uuid.UUID, since: datetime) -> float:
    total = await db.scalar(
        select(func.coalesce(func.sum(QueryLog.cost_usd), 0.0)).where(
            QueryLog.tenant_id == tenant_id, QueryLog.created_at >= since
        )
    )
    return float(total or 0.0)


async def check_budget(
    db: AsyncSession,
    settings: Settings,
    *,
    tenant_id: uuid.UUID,
    user_id: uuid.UUID,
    request: Request,
) -> None:
    """Raise the alarm when today's spend has reached the budget; refuse if set to block."""
    budget = settings.daily_budget_usd
    if budget is None:
        return
    today = start_of_day()
    spent = await spent_since(db, tenant_id, today)
    if spent < budget:
        return
    if (tenant_id, today.date()) not in _alarmed:
        _alarmed.add((tenant_id, today.date()))
        BUDGET_ALARMS.labels(settings.budget_action).inc()
        log.warning(
            "budget.exceeded",
            tenant_id=str(tenant_id),
            spent_usd=round(spent, 4),
            budget_usd=budget,
            action=settings.budget_action,
        )
        audit(
            db,
            "budget.exceeded",
            tenant_id=tenant_id,
            user_id=user_id,
            request=request,
            spent_usd=round(spent, 4),
            budget_usd=budget,
            budget_action=settings.budget_action,
        )
        await db.commit()
    if settings.budget_action == "block":
        raise AppError(
            "budget_exceeded",
            "Your organisation has used today's question budget. "
            "Please try again tomorrow, or ask an administrator.",
            429,
        )


def reset_alarms() -> None:
    """For tests."""
    _alarmed.clear()
