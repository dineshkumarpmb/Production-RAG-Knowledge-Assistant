"""GET /metrics: Prometheus exposition format (definitions in app.core.metrics)."""

import hmac

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.deps import SettingsDep
from app.core.errors import AppError

router = APIRouter(include_in_schema=False)


@router.get("/metrics")
async def metrics(request: Request, settings: SettingsDep) -> Response:
    """Prometheus exposition format. With METRICS_TOKEN set, a matching bearer token is
    required; in production the endpoint is off unless a token is set."""
    token = settings.metrics_token.get_secret_value() if settings.metrics_token else None
    if not settings.metrics_enabled or (settings.is_prod and not token):
        raise AppError("not_found", "Not found.", 404)
    if token:
        given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(given.encode(), token.encode()):
            raise AppError("unauthenticated", "A valid metrics token is required.", 401)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
