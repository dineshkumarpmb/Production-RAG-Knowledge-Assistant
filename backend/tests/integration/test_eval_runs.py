"""GET /admin/eval-runs: admins see their own organisation's evaluation runs, newest first."""

import uuid

import httpx
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import EvalRun, Role, Tenant, User
from tests.conftest import Identity


async def test_eval_runs_are_admin_only_and_scoped_to_the_organisation(
    client: httpx.AsyncClient,
    identity: Identity,
    sync_sessions: sessionmaker[Session],
    tenant_and_user: tuple[uuid.UUID, uuid.UUID],
) -> None:
    tenant, alice = tenant_and_user
    with sync_sessions() as s, s.begin():
        other = Tenant(name="globex")
        s.add(other)
        s.flush()
        for kind, tenant_id in (("retrieval", tenant), ("answers", tenant), ("answers", other.id)):
            s.add(
                EvalRun(
                    tenant_id=tenant_id,
                    kind=kind,
                    dataset="qa.jsonl (dev)",
                    split="dev",
                    config={"model": "claude-opus-5-5"},
                    metrics={"correctness_score": 0.8},
                    git_sha="abc123",
                )
            )

    identity.user_id = alice  # an editor
    assert (await client.get("/admin/eval-runs")).status_code == 403

    with sync_sessions() as s, s.begin():
        user = s.get(User, alice)
        assert user is not None
        user.role = Role.ADMIN
    runs = (await client.get("/admin/eval-runs")).json()
    assert sorted(r["kind"] for r in runs) == ["answers", "retrieval"]  # not globex's run
    assert all(r["metrics"] == {"correctness_score": 0.8} for r in runs)
    assert all(r["git_sha"] == "abc123" for r in runs)
    only = (await client.get("/admin/eval-runs", params={"kind": "retrieval"})).json()
    assert [r["kind"] for r in only] == ["retrieval"]
