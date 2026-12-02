"""GET /admin/usage: questions, spend, tokens and latency for the admin's organisation, per
day, per user and per model, from the query log, with today's spend against the budget.

Live operational metrics (request rates, stage latencies as they happen) are in Prometheus;
this report is the durable, per-organisation view that survives restarts.
"""

import math
import uuid
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel
from sqlalchemy import select

from app.api.deps import AdminPrincipal, DbSession, SettingsDep
from app.core.budget import start_of_day
from app.db.models import QueryLog, User

router = APIRouter(prefix="/admin", tags=["admin"])

LATENCY_STAGES = ("total", "first_token", "retrieval", "rerank", "rewrite", "generation")


class UsageDay(BaseModel):
    date: date
    questions: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    not_found: int = 0
    errors: int = 0


class UsageUser(BaseModel):
    user_id: uuid.UUID
    email: str | None
    questions: int
    cost_usd: float
    last_asked: datetime


class UsageModel(BaseModel):
    model: str
    questions: int
    cost_usd: float
    input_tokens: int
    output_tokens: int


class LatencyStage(BaseModel):
    stage: str
    samples: int
    p50_ms: float | None
    p95_ms: float | None


class UsageReport(BaseModel):
    days: int
    since: datetime
    questions: int
    cost_usd: float
    cost_per_question_usd: float | None
    p95_cost_per_question_usd: float | None
    cache_read_share: float | None  # cached input tokens / all input tokens (prompt caching)
    today_cost_usd: float
    daily_budget_usd: float | None
    budget_action: Literal["alert", "block"]
    budget_exceeded: bool
    daily: list[UsageDay]
    users: list[UsageUser]
    models: list[UsageModel]
    latency: list[LatencyStage]


@dataclass
class _Row:
    created_at: datetime
    user_id: uuid.UUID
    model: str | None
    cost_usd: float
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    latency_ms: dict[str, float]
    not_found: bool
    error: str | None


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q / 100 * len(ordered))) - 1]


def _ms(value: float | None) -> float | None:
    return round(value, 1) if value is not None else None


def _utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)  # SQLite drops the zone


def summarise(
    rows: Iterable[_Row],
    *,
    days: int,
    today: date,
    emails: dict[uuid.UUID, str],
    budget: float | None,
    budget_action: Literal["alert", "block"],
) -> UsageReport:
    rows = list(rows)
    first = today - timedelta(days=days - 1)
    daily = {
        first + timedelta(days=i): UsageDay(date=first + timedelta(days=i)) for i in range(days)
    }
    users: dict[uuid.UUID, UsageUser] = {}
    models: dict[str, UsageModel] = {}
    latencies: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        day = daily.get(_utc(r.created_at).date())
        if day is not None:
            day.questions += 1
            day.cost_usd += r.cost_usd
            day.input_tokens += r.input_tokens
            day.output_tokens += r.output_tokens
            day.cache_read_tokens += r.cache_read_tokens
            day.not_found += r.not_found
            day.errors += r.error is not None
        user = users.setdefault(
            r.user_id,
            UsageUser(
                user_id=r.user_id,
                email=emails.get(r.user_id),
                questions=0,
                cost_usd=0.0,
                last_asked=_utc(r.created_at),
            ),
        )
        user.questions += 1
        user.cost_usd += r.cost_usd
        user.last_asked = max(user.last_asked, _utc(r.created_at))
        if r.model:
            m = models.setdefault(
                r.model,
                UsageModel(
                    model=r.model, questions=0, cost_usd=0.0, input_tokens=0, output_tokens=0
                ),
            )
            m.questions += 1
            m.cost_usd += r.cost_usd
            m.input_tokens += r.input_tokens
            m.output_tokens += r.output_tokens
        if r.error is None:  # failed and cancelled answers would distort the timings
            for stage in LATENCY_STAGES:
                if (value := r.latency_ms.get(stage)) is not None:
                    latencies[stage].append(float(value))

    for d in daily.values():
        d.cost_usd = round(d.cost_usd, 6)
    for u in users.values():
        u.cost_usd = round(u.cost_usd, 6)
    for m in models.values():
        m.cost_usd = round(m.cost_usd, 6)
    costs = [r.cost_usd for r in rows]
    total = sum(costs)
    input_all = sum(r.input_tokens + r.cache_read_tokens + r.cache_write_tokens for r in rows)
    today_cost = round(daily[today].cost_usd, 6) if today in daily else 0.0
    return UsageReport(
        days=days,
        since=datetime.combine(first, datetime.min.time(), tzinfo=UTC),
        questions=len(rows),
        cost_usd=round(total, 6),
        cost_per_question_usd=round(total / len(rows), 6) if rows else None,
        p95_cost_per_question_usd=(
            round(p, 6) if (p := percentile(costs, 95)) is not None else None
        ),
        cache_read_share=(
            round(sum(r.cache_read_tokens for r in rows) / input_all, 3) if input_all else None
        ),
        today_cost_usd=today_cost,
        daily_budget_usd=budget,
        budget_action=budget_action,
        budget_exceeded=budget is not None and today_cost >= budget,
        daily=list(daily.values()),
        users=sorted(users.values(), key=lambda u: (-u.cost_usd, -u.questions)),
        models=sorted(models.values(), key=lambda m: -m.cost_usd),
        latency=[
            LatencyStage(
                stage=s,
                samples=len(latencies[s]),
                p50_ms=_ms(percentile(latencies[s], 50)),
                p95_ms=_ms(percentile(latencies[s], 95)),
            )
            for s in LATENCY_STAGES
            if latencies[s]
        ],
    )


@router.get("/usage")
async def usage(
    db: DbSession,
    admin: AdminPrincipal,
    settings: SettingsDep,
    days: Annotated[int, Query(ge=1, le=90)] = 30,
) -> UsageReport:
    """Spend and latency of this organisation's questions over the last `days` UTC days
    (including today). Costs cover answers, query rewriting, summaries and hosted reranking."""
    today = datetime.now(UTC).date()
    since = start_of_day(today - timedelta(days=days - 1))
    result = await db.execute(
        select(
            QueryLog.created_at,
            QueryLog.user_id,
            QueryLog.model,
            QueryLog.cost_usd,
            QueryLog.input_tokens,
            QueryLog.output_tokens,
            QueryLog.cache_read_tokens,
            QueryLog.cache_write_tokens,
            QueryLog.latency_ms,
            QueryLog.not_found,
            QueryLog.error,
        ).where(QueryLog.tenant_id == admin.tenant_id, QueryLog.created_at >= since)
    )
    rows = [_Row(*r) for r in result]
    user_ids = {r.user_id for r in rows}
    emails = (
        {
            user_id: email
            for user_id, email in await db.execute(
                select(User.id, User.email).where(User.id.in_(user_ids))
            )
        }
        if user_ids
        else {}
    )
    return summarise(
        rows,
        days=days,
        today=today,
        emails=emails,
        budget=settings.daily_budget_usd,
        budget_action=settings.budget_action,
    )
