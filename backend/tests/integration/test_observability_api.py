"""Metrics endpoint, request tracing through a streamed answer, the daily budget, and the
admin usage report (SQLite; fake retrieval and LLM)."""

import uuid

import httpx
from fastapi import FastAPI
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.budget import reset_alarms
from app.core.config import Settings, get_settings
from app.db.models import AuditLog, QueryLog, Role, User
from tests.integration.test_chat_api import FakeRetriever, ask, new_conversation, retriever  # noqa: F401


def use_settings(app: FastAPI, settings: Settings, **changes: object) -> None:
    changed = settings.model_copy(update=changes)
    app.dependency_overrides[get_settings] = lambda: changed


async def test_metrics_are_labelled_by_route_template(client: httpx.AsyncClient) -> None:
    missing = uuid.uuid4()
    assert (await client.get(f"/documents/{missing}")).status_code == 404
    body = (await client.get("/metrics")).text
    assert (
        'rag_http_requests_total{method="GET",route="/documents/{document_id}",status="404"}'
        in body
    )
    assert str(missing) not in body  # raw paths never become labels
    assert "rag_http_request_duration_seconds_bucket" in body


async def test_metrics_token_and_production_default(
    app: FastAPI, client: httpx.AsyncClient, settings: Settings
) -> None:
    use_settings(app, settings, metrics_token=SecretStr("scrape-me"))
    assert (await client.get("/metrics")).status_code == 401
    ok = await client.get("/metrics", headers={"Authorization": "Bearer scrape-me"})
    assert ok.status_code == 200 and ok.headers["content-type"].startswith("text/plain")

    use_settings(app, settings, env="prod", metrics_token=None)
    assert (await client.get("/metrics")).status_code == 404  # never public in production


async def test_an_answer_is_one_trace_and_its_stage_timings_are_logged(
    client: httpx.AsyncClient,
    retriever: FakeRetriever,  # noqa: F811
    spans: InMemorySpanExporter,
    sync_sessions: sessionmaker[Session],
) -> None:
    conversation_id = await new_conversation(client)
    trace_parent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    response = await client.post(
        f"/chat/{conversation_id}/messages",
        json={"content": "What is the hotel limit?"},
        headers={"traceparent": trace_parent},
    )
    assert response.status_code == 200

    finished = {s.name: s for s in spans.get_finished_spans()}
    server = finished["POST /chat/{conversation_id}/messages"]
    assert {"retrieve", "generate"} <= set(finished)
    # The caller's trace continues here, and every stage belongs to it.
    assert format(server.context.trace_id, "032x") == "0af7651916cd43dd8448eb211c80319c"
    assert {finished[n].context.trace_id for n in ("retrieve", "generate")} == {
        server.context.trace_id
    }
    generate = finished["generate"].attributes or {}
    assert generate["llm.output_tokens"] == 80 and generate["llm.model"] == "fake-claude"

    with sync_sessions() as s:
        log = s.scalars(select(QueryLog)).one()
    assert {"retrieval", "first_token", "generation", "total"} <= set(log.latency_ms)


async def test_budget_alarm_then_block(
    app: FastAPI,
    client: httpx.AsyncClient,
    settings: Settings,
    retriever: FakeRetriever,  # noqa: F811
    sync_sessions: sessionmaker[Session],
) -> None:
    reset_alarms()
    conversation_id = await new_conversation(client)
    use_settings(app, settings, daily_budget_usd=0.005)
    await ask(client, conversation_id, "first")  # spend 0.0067, over the budget
    await ask(client, conversation_id, "second")  # alert: still answered
    await ask(client, conversation_id, "third")  # the alarm is raised once a day
    with sync_sessions() as s:
        alarms = list(s.scalars(select(AuditLog).where(AuditLog.action == "budget.exceeded")))
    assert len(alarms) == 1
    assert alarms[0].details["budget_usd"] == 0.005

    use_settings(app, settings, daily_budget_usd=0.005, budget_action="block")
    refused = await client.post(f"/chat/{conversation_id}/messages", json={"content": "fourth"})
    assert refused.status_code == 429
    assert refused.json()["code"] == "budget_exceeded"
    with sync_sessions() as s:
        assert len(list(s.scalars(select(QueryLog)))) == 3  # nothing spent on the refusal
    reset_alarms()


async def test_usage_report_is_for_admins_of_the_organisation(
    app: FastAPI,
    client: httpx.AsyncClient,
    settings: Settings,
    retriever: FakeRetriever,  # noqa: F811
    sync_sessions: sessionmaker[Session],
    tenant_and_user: tuple[uuid.UUID, uuid.UUID],
) -> None:
    conversation_id = await new_conversation(client)
    await ask(client, conversation_id, "What is the hotel limit?")
    assert (await client.get("/admin/usage")).status_code == 403  # alice is an editor

    with sync_sessions() as s, s.begin():
        user = s.get(User, tenant_and_user[1])
        assert user is not None
        user.role = Role.ADMIN
    use_settings(app, settings, daily_budget_usd=1.0)
    report = (await client.get("/admin/usage", params={"days": 7})).json()
    assert report["questions"] == 1 and len(report["daily"]) == 7
    assert report["daily"][-1]["questions"] == 1
    assert report["cost_usd"] == report["today_cost_usd"] > 0
    assert report["budget_exceeded"] is False and report["daily_budget_usd"] == 1.0
    assert [u["email"] for u in report["users"]] == ["alice@acme.test"]
    assert {s["stage"] for s in report["latency"]} >= {"total", "first_token", "retrieval"}
