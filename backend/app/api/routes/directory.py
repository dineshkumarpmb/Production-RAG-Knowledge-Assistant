"""People and groups of the caller's organisation, for picking whom to share a document with.

Any signed-in user may read it: owners who are editors (not admins) share their own documents
and need to choose a colleague or group. Only names are returned, never roles or status, and
only for the caller's own organisation. Deactivated users are left out.
"""

import uuid

from fastapi import APIRouter
from pydantic import BaseModel
from sqlalchemy import select

from app.api.deps import CurrentPrincipal, DbSession
from app.db.models import Group, User

router = APIRouter(tags=["directory"])


class DirectoryUser(BaseModel):
    id: uuid.UUID
    email: str


class DirectoryGroup(BaseModel):
    id: uuid.UUID
    name: str


class Directory(BaseModel):
    users: list[DirectoryUser]
    groups: list[DirectoryGroup]


@router.get("/directory")
async def directory(db: DbSession, principal: CurrentPrincipal) -> Directory:
    """Active users and groups of the caller's organisation (IDs and names), for sharing."""
    users = await db.execute(
        select(User.id, User.email)
        .where(User.tenant_id == principal.tenant_id, User.is_active.is_(True))
        .order_by(User.email)
    )
    groups = await db.execute(
        select(Group.id, Group.name)
        .where(Group.tenant_id == principal.tenant_id)
        .order_by(Group.name)
    )
    return Directory(
        users=[DirectoryUser(id=i, email=e) for i, e in users],
        groups=[DirectoryGroup(id=i, name=n) for i, n in groups],
    )
