"""The evaluation organisation's accounts, created by `load_corpus --manifest`.

- admin: uploads the corpus (owns every document).
- staff: an ordinary member; reads documents shared with the whole organisation.
- finance: also in the Finance group, which alone can read the `"access": "finance"` documents.

Questions name `staff` or `finance` as their `user`; the harness asks as that account, so the
same access rules as in the app apply (and leaks are measured).
"""

import uuid
from typing import Any

from sqlalchemy import select

from app.db.access import Principal
from app.db.models import User, UserGroup

EVAL_ORGANISATION = "Evaluation"
EVAL_GROUP = "Finance"
EVAL_USERS = {
    "admin": "eval-admin@example.com",
    "staff": "eval-staff@example.com",
    "finance": "eval-finance@example.com",
}


async def principals(sessions: Any, names: list[str]) -> dict[str, Principal]:
    """Principals (with their groups) for the named evaluation users."""
    emails = {name: EVAL_USERS[name] for name in names}
    async with sessions() as session:
        users = {
            u.email: u
            for u in await session.scalars(select(User).where(User.email.in_(emails.values())))
        }
        missing = sorted(e for e in emails.values() if e not in users)
        if missing:
            raise SystemExit(
                f"Unknown evaluation users {missing}: run `python -m app.evaluation.load_corpus "
                "--manifest` first"
            )
        ids = [u.id for u in users.values()]
        groups: dict[uuid.UUID, list[uuid.UUID]] = {}
        for user_id, group_id in await session.execute(
            select(UserGroup.user_id, UserGroup.group_id).where(UserGroup.user_id.in_(ids))
        ):
            groups.setdefault(user_id, []).append(group_id)
    return {
        name: Principal.of(users[email], tuple(groups.get(users[email].id, [])))
        for name, email in emails.items()
    }
