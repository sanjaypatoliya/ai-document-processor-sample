"""
RAG service — Voyage AI embeddings + pgvector similarity search + streaming Claude answer (Claude on Amazon Bedrock).

Flow:
  1. Embed the user question via Voyage AI (voyage-3), with retry/backoff on rate limits
  2. Find similar chunks in pgvector, filtered by a minimum similarity score
  3. Stream Claude's answer with retrieved chunks as context via SSE
  4. Return source citations (chunk index + page number) with the done event
"""
import asyncio
import json
import random
import threading
import time
from typing import AsyncGenerator

import voyageai
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from voyageai.error import RateLimitError

from app.services.bedrock_client import get_bedrock_client, get_model_id

_TOP_K = 5

# Widen the candidate pool, then filter by similarity instead of trusting a flat top-k:
# an eval against this pipeline found most of a flat top-5/top-8 was noise below ~0.3
# similarity, with zero recall lost by filtering it out. See the retrieval-quality-tuning
# write-up for the full before/after numbers.
_POOL_SIZE = 15
_SIMILARITY_THRESHOLD = 0.3

# Voyage's free tier (no payment method) allows 3 requests/minute — retry with backoff
# instead of letting a rate limit surface as a raw 500.
_EMBED_MAX_ATTEMPTS = 4
_EMBED_BACKOFF_SECONDS = (20, 40, 60)

_SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions about a specific document.
Use ONLY the provided document excerpts to answer the question.
If the answer is not in the excerpts, say "I couldn't find that information in the document."
Be concise and accurate. Cite the page number when referencing specific content."""


class EmbeddingError(Exception):
    """Question could not be embedded for search."""


async def embed_question(question: str, voyage_api_key: str) -> list[float]:
    """Embed a user query using Voyage AI, retrying on rate limits."""
    loop = asyncio.get_event_loop()

    def _embed() -> list[float]:
        client = voyageai.Client(api_key=voyage_api_key)
        for attempt in range(_EMBED_MAX_ATTEMPTS):
            try:
                result = client.embed([question], model="voyage-3", input_type="query")
                return result.embeddings[0]
            except RateLimitError as e:
                if attempt == _EMBED_MAX_ATTEMPTS - 1:
                    raise EmbeddingError("Voyage AI rate limit exceeded.") from e
                delay = _EMBED_BACKOFF_SECONDS[attempt] + random.uniform(0, 5)
                time.sleep(delay)
        raise EmbeddingError("Voyage AI embedding failed after retries.")

    return await loop.run_in_executor(None, _embed)


async def find_relevant_chunks(
    db: AsyncSession,
    document_id: str,
    query_embedding: list[float],
) -> list[dict]:
    """Find similar chunks using pgvector cosine similarity, filtered by a minimum score."""
    # Increase ivfflat probes for better recall at query time
    await db.execute(text("SET LOCAL ivfflat.probes = 10"))

    result = await db.execute(
        text("""
            SELECT chunk_index, page_number, content, similarity FROM (
                SELECT chunk_index, page_number, content,
                       1 - (embedding_vec <=> CAST(:embedding AS vector)) AS similarity
                FROM document_chunks
                WHERE document_id = :document_id
                  AND embedding_vec IS NOT NULL
                ORDER BY embedding_vec <=> CAST(:embedding AS vector)
                LIMIT :pool_size
            ) pool
            WHERE similarity >= :threshold
            ORDER BY similarity DESC
            LIMIT :top_k
        """),
        {
            "document_id": document_id,
            "embedding": str(query_embedding),
            "pool_size": _POOL_SIZE,
            "threshold": _SIMILARITY_THRESHOLD,
            "top_k": _TOP_K,
        },
    )
    return [
        {
            "chunk_index": row.chunk_index,
            "page_number": row.page_number,
            "content": row.content,
            "similarity": float(row.similarity),
        }
        for row in result
    ]


_STREAM_DONE = object()


async def _stream_claude(system: str, user_message: str) -> AsyncGenerator[str, None]:
    """
    Yield text deltas from Bedrock's converse_stream.

    boto3 is synchronous, so the stream is read in a worker thread and handed to the event loop
    through a queue; the SSE generator stays non-blocking without an async-boto3 dependency.
    """
    client = get_bedrock_client()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()  # set when the consumer goes away (client disconnected)

    def read_stream() -> None:
        try:
            response = client.converse_stream(
                modelId=get_model_id(),
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user_message}]}],
                inferenceConfig={"maxTokens": 1024},
            )
            for event in response["stream"]:
                if stop.is_set():
                    break
                delta = event.get("contentBlockDelta")
                if delta and "text" in delta["delta"]:
                    loop.call_soon_threadsafe(queue.put_nowait, delta["delta"]["text"])
        except Exception as exc:  # surfaced to the consumer below
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, _STREAM_DONE)

    loop.run_in_executor(None, read_stream)
    try:
        while True:
            item = await queue.get()
            if item is _STREAM_DONE:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()


async def stream_rag_answer(
    question: str,
    chunks: list[dict],
) -> AsyncGenerator[str, None]:
    """
    Stream Claude's answer as SSE tokens, then emit a done event with source citations.

    SSE event format:
        data: {"type": "chunk", "text": "The answer is..."}
        data: {"type": "done", "sources": [{"page_number": 1, "content": "..."}]}
    """
    context = "\n\n".join(
        f"[Page {c['page_number']}]:\n{c['content']}"
        for c in chunks
    )

    user_message = f"Document excerpts:\n{context}\n\nQuestion: {question}"
    async for text_chunk in _stream_claude(_SYSTEM_PROMPT, user_message):
        yield f"data: {json.dumps({'type': 'chunk', 'text': text_chunk})}\n\n"

    sources = [
        {
            "chunk_index": c["chunk_index"],
            "page_number": c["page_number"],
            "content": c["content"][:200],
        }
        for c in chunks
    ]
    yield f"data: {json.dumps({'type': 'done', 'sources': sources})}\n\n"
