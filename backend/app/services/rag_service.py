"""
RAG service — Voyage AI embeddings + pgvector similarity search + streaming Claude answer.

Flow:
  1. Embed the user question via Voyage AI (voyage-3)
  2. Find top-5 similar chunks in pgvector using cosine similarity
  3. Stream Claude's answer with retrieved chunks as context via SSE
  4. Return source citations (chunk index + page number) with the done event
"""
import asyncio
import json
from typing import AsyncGenerator

import anthropic
import voyageai
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

_TOP_K = 5

_SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions about a specific document.
Use ONLY the provided document excerpts to answer the question.
If the answer is not in the excerpts, say "I couldn't find that information in the document."
Be concise and accurate. Cite the page number when referencing specific content."""


async def embed_question(question: str, voyage_api_key: str) -> list[float]:
    """Embed a user query using Voyage AI."""
    loop = asyncio.get_event_loop()

    def _embed() -> list[float]:
        client = voyageai.Client(api_key=voyage_api_key)
        result = client.embed([question], model="voyage-3", input_type="query")
        return result.embeddings[0]

    return await loop.run_in_executor(None, _embed)


async def find_relevant_chunks(
    db: AsyncSession,
    document_id: str,
    query_embedding: list[float],
) -> list[dict]:
    """Find the top-k most similar chunks using pgvector cosine similarity."""
    # Increase ivfflat probes for better recall at query time
    await db.execute(text("SET LOCAL ivfflat.probes = 10"))

    result = await db.execute(
        text("""
            SELECT chunk_index, page_number, content,
                   1 - (embedding_vec <=> CAST(:embedding AS vector)) AS similarity
            FROM document_chunks
            WHERE document_id = :document_id
              AND embedding_vec IS NOT NULL
            ORDER BY embedding_vec <=> CAST(:embedding AS vector)
            LIMIT :top_k
        """),
        {
            "document_id": document_id,
            "embedding": str(query_embedding),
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


async def stream_rag_answer(
    question: str,
    chunks: list[dict],
    anthropic_api_key: str,
    model: str = "claude-sonnet-4-6",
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

    client = anthropic.AsyncAnthropic(api_key=anthropic_api_key)

    async with client.messages.stream(
        model=model,
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"Document excerpts:\n{context}\n\nQuestion: {question}",
        }],
    ) as stream:
        async for text_chunk in stream.text_stream:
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
