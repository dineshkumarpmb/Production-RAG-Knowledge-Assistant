from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEV_JWT_SECRET = "dev-only-insecure-jwt-secret-change-me"  # noqa: S105


class Settings(BaseSettings):
    """Application settings, read from environment variables and `.env`."""

    # env_ignore_empty: Compose passes unset variables as "", which should mean "use the default".
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    env: str = "dev"  # dev | test | prod
    log_level: str = "INFO"
    log_json: bool = True

    # The app connects as `rag_app`, an ordinary role, so Postgres row-level security applies;
    # migrations run as the owner (`rag`), which RLS does not restrict.
    database_url: str = "postgresql+psycopg://rag_app:rag_app@localhost:5433/rag"
    migration_database_url: str | None = None  # None: use database_url
    app_db_password: SecretStr = SecretStr("rag_app")  # set on the rag_app role by migration 0005
    redis_url: str = "redis://localhost:6379/0"

    storage_dir: Path = Path("./data/uploads")

    # Upload limits
    max_upload_bytes: int = 50 * 1024 * 1024
    max_docx_uncompressed_bytes: int = 200 * 1024 * 1024

    # Parsing
    low_text_page_chars: int = 50  # pages with less text are flagged as OCR candidates
    docx_virtual_page_chars: int = 3000  # target size of a DOCX "virtual page"

    # Chunking (tuned in Phase 9)
    chunk_target_tokens: int = 500
    chunk_overlap_ratio: float = 0.15
    chunk_contextual_header: bool = True  # embed "title > heading path" with each chunk

    # Embeddings. Both default models produce 1024-dim vectors (see db.models.EMBEDDING_DIM).
    embedding_provider: Literal["voyage", "local"] = "voyage"
    embedding_model: str | None = None  # None: voyage-4 / BAAI/bge-m3 depending on the provider
    embedding_price_per_million_tokens: float | None = None  # None: provider default
    voyage_api_key: SecretStr | None = None
    voyage_base_url: str = "https://api.voyageai.com/v1"
    embedding_batch_size: int = 128
    embedding_max_batch_tokens: int = 100_000  # Voyage allows 320K for voyage-4; stay well under
    embedding_max_retries: int = 5
    embedding_requests_per_minute: int = 300
    embedding_timeout_seconds: float = 60.0

    # Near-duplicate documents: SimHash Hamming distance (out of 64 bits) at or below this
    near_duplicate_max_distance: int = 3

    # Retrieval (Phase 3)
    retrieval_candidates: int = 50  # top-N from each of keyword and vector search
    retrieval_rrf_k: int = 60
    retrieval_keyword_weight: float = 1.0
    retrieval_vector_weight: float = 1.0
    hnsw_ef_search: int = 100  # higher = better recall, slower; must be >= candidates

    # Reranking (Phase 4)
    reranker_provider: Literal["local", "voyage", "none"] = "local"
    reranker_model: str | None = None  # None: provider default (see app.rerank)
    reranker_price_per_million_tokens: float | None = None  # None: provider default
    rerank_candidates: int = 30  # fused results the reranker scores
    rerank_top_k: int = 8  # chunks kept for the answer context
    rerank_min_score: float | None = None  # best score below this: "not found in your documents"
    rerank_max_length: int = 512  # tokens per (query, chunk) pair for local cross-encoders
    context_token_budget: int = 3000

    # Answer generation with Claude (Phase 5). The SDK also reads ANTHROPIC_API_KEY itself.
    anthropic_api_key: SecretStr | None = None
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    llm_max_tokens: int = 16000  # thinking counts toward this as well as the answer
    llm_fallbacks: bool = True  # re-run refused requests on Anthropic's recommended model
    llm_timeout_seconds: float = 120.0
    llm_max_retries: int = 2
    # Conversations (Phase 7). A cheaper model rewrites follow-ups into standalone search queries
    # and keeps a running summary of older turns.
    llm_helper_model: str = "claude-haiku-5-5"
    chat_history_messages: int = 6  # most recent messages Claude sees verbatim
    chat_history_max_chars: int = 2000  # per message; longer ones are shortened
    chat_summary_after_messages: int = 10  # summarise older turns once history exceeds this

    # Per-model prices in USD per million tokens, overriding app.generation.pricing, e.g.
    # {"claude-opus-5-5": {"input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5}}
    llm_prices: dict[str, dict[str, float]] = {}

    # Local models. With MODEL_SERVER_URL set, the API and worker call one shared model
    # server (the `models` service) instead of each loading its own copy of the models.
    model_server_url: str | None = None
    model_server_timeout_seconds: float = 120.0
    local_model_device: str | None = None  # "cpu" / "cuda"; None picks automatically
    local_model_dtype: Literal["float32", "float16", "bfloat16"] = "float32"

    # Authentication (Phase 6)
    jwt_secret: SecretStr = SecretStr(DEV_JWT_SECRET)  # refused when ENV=prod
    access_token_minutes: int = 15
    refresh_token_days: int = 14
    allow_registration: bool = True  # POST /auth/register creates an organisation + its admin

    # Web security
    cors_origins: list[str] = ["http://localhost:5173"]  # the Vite dev server (Phase 8)
    rate_limit_chat_per_minute: int = 20
    rate_limit_search_per_minute: int = 60
    rate_limit_upload_per_minute: int = 30
    rate_limit_login_per_minute: int = 10

    # Observability (Phase 10). Spans are exported over OTLP/HTTP when an endpoint is set (the
    # standard OTEL_EXPORTER_OTLP_ENDPOINT variable, e.g. http://jaeger:4318).
    otel_exporter_otlp_endpoint: str | None = None
    otel_service_name: str = "rag-api"
    otel_sample_ratio: float = 1.0  # share of traces kept (parent-based)
    metrics_enabled: bool = True  # Prometheus metrics at GET /metrics
    metrics_token: SecretStr | None = None  # bearer token for /metrics; required when ENV=prod

    # Cost control (Phase 10): an organisation's answer spend per UTC day, in USD.
    daily_budget_usd: float | None = None  # None: no budget
    budget_action: Literal["alert", "block"] = "alert"  # block: refuse questions once spent

    # Performance (Phase 10)
    query_embedding_cache_size: int = 1000  # recent query embeddings kept in memory; 0: off
    db_pool_size: int = 10  # per API process; a hybrid search holds up to 3 connections
    db_max_overflow: int = 20
    db_pool_timeout_seconds: float = 30.0

    # Load testing without an API key or spend: a simulated generator streams a cited extract
    # with Claude-like timing. Refused when ENV=prod.
    llm_provider: Literal["anthropic", "simulated"] = "anthropic"
    simulated_first_token_ms: int = 800
    simulated_tokens_per_second: float = 80.0

    @property
    def is_prod(self) -> bool:
        return self.env == "prod"

    @property
    def migrations_url(self) -> str:
        return self.migration_database_url or self.database_url


@lru_cache
def get_settings() -> Settings:
    return Settings()
