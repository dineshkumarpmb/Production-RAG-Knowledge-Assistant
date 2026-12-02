"""Record evaluation runs in the `eval_runs` table (shown to admins of the evaluation
organisation under GET /admin/eval-runs)."""

from typing import Any

import structlog
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.db.models import EvalRun, User
from app.db.session import get_sync_sessionmaker
from app.evaluation.users import EVAL_USERS

log = structlog.get_logger(__name__)


def record_run(
    kind: str,
    dataset: str,
    split: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    git_sha: str | None,
    report_path: str | None,
) -> None:
    """Best effort: a run whose report is written should not fail because the database is
    unreachable; the report file stays the source of truth."""
    try:
        with get_sync_sessionmaker()() as session, session.begin():
            tenant_id = session.scalar(
                select(User.tenant_id).where(User.email == EVAL_USERS["admin"])
            )
            session.add(
                EvalRun(
                    tenant_id=tenant_id,
                    kind=kind,
                    dataset=dataset,
                    split=split,
                    config=config,
                    metrics=metrics,
                    git_sha=git_sha,
                    report_path=report_path,
                )
            )
    except SQLAlchemyError as exc:
        log.warning("eval.run_not_recorded", error=str(exc))
        print(f"Note: the run was not recorded in eval_runs ({type(exc).__name__}).")
