"""Recent query embeddings, in memory: a repeated question (the same text, the same model)
skips the embedding call. Document embeddings have their own cache in the database
(app.embeddings.cache); query embeddings are cheap individually but sit on every search's
critical path, which is what this saves.

One cache per API process, shared by every request; used only from the event loop thread.
"""

from collections import OrderedDict
from functools import lru_cache

from app.core.metrics import QUERY_EMBEDDING_CACHE


class QueryEmbeddingCache:
    def __init__(self, size: int) -> None:
        self.size = size
        self._items: OrderedDict[tuple[str, str], list[float]] = OrderedDict()

    def get(self, model: str, query: str) -> list[float] | None:
        vector = self._items.get((model, query))
        if vector is None:
            QUERY_EMBEDDING_CACHE.labels("miss").inc()
            return None
        self._items.move_to_end((model, query))
        QUERY_EMBEDDING_CACHE.labels("hit").inc()
        return vector

    def put(self, model: str, query: str, vector: list[float]) -> None:
        if self.size <= 0:
            return
        self._items[(model, query)] = vector
        self._items.move_to_end((model, query))
        while len(self._items) > self.size:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)


@lru_cache
def get_query_embedding_cache(size: int) -> QueryEmbeddingCache | None:
    return QueryEmbeddingCache(size) if size > 0 else None
