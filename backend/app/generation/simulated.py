"""A stand-in for Claude, for load testing (LLM_PROVIDER=simulated).

It streams a short, cited extract of the first passage with Claude-like timing (a wait before
the first token, then a steady token rate), so a load test exercises everything this service
does (auth, retrieval, reranking, streaming, saving, logging) without an API key or spend.
It measures this system, not Claude: a separate small run with the real model gives the model's
own latency. The API refuses to start with it when ENV=prod.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace

from app.generation.citations import CitationResolver
from app.generation.prompts import HistoryMessage
from app.generation.types import (
    CitationAdded,
    Completed,
    GenerationEvent,
    Span,
    TextDelta,
    Usage,
    UsageUpdate,
)
from app.retrieval.context import ContextBlock

_CHARS_PER_TOKEN = 4
_LEAD = "According to the documents, "
_MAX_CITED_CHARS = 600


class SimulatedAnswerGenerator:
    model = "simulated"

    def __init__(self, first_token_ms: int = 800, tokens_per_second: float = 80.0) -> None:
        self.first_token_seconds = first_token_ms / 1000
        self.tokens_per_second = tokens_per_second

    async def stream(
        self,
        question: str,
        blocks: Sequence[ContextBlock],
        history: Sequence[HistoryMessage] = (),
        summary: str | None = None,
    ) -> AsyncIterator[GenerationEvent]:
        context_chars = sum(len(b.text) for b in blocks) + len(question)
        usage = Usage(input_tokens=context_chars // _CHARS_PER_TOKEN + 1500)  # + system prompt
        yield UsageUpdate(usage, self.model)
        await asyncio.sleep(self.first_token_seconds)
        yield TextDelta(_LEAD)

        segment = blocks[0].segments[0] if blocks[0].segments else None
        cited = (segment.text if segment else blocks[0].text)[:_MAX_CITED_CHARS]
        words = cited.split(" ")
        for i in range(0, len(words), 8):  # ~8 words (~10 tokens) per delta
            piece = " ".join(words[i : i + 8]) + (" " if i + 8 < len(words) else "")
            await asyncio.sleep(len(piece) / _CHARS_PER_TOKEN / self.tokens_per_second)
            yield TextDelta(piece)

        citation = CitationResolver(blocks).resolve(
            SimpleNamespace(
                document_index=0, start_block_index=0, end_block_index=1, cited_text=cited
            )
        )
        citations = [citation] if citation else []
        if citation:
            yield CitationAdded(index=0, citation=citation, span_start=len(_LEAD))
        yield Completed(
            text=_LEAD + cited,
            spans=[Span(len(_LEAD), len(_LEAD) + len(cited), [0])] if citation else [],
            citations=citations,
            stop_reason="end_turn",
            model=self.model,
            fallback_used=False,
            truncated=False,
            refusal_category=None,
            usage=Usage(
                input_tokens=usage.input_tokens,
                output_tokens=(len(_LEAD) + len(cited)) // _CHARS_PER_TOKEN,
            ),
        )
