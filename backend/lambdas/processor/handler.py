"""
Lambda Processor — triggered by SNS notification from Textract.

Flow:
  Textract job completes → SNS topic → this Lambda
  → fetch Textract results (paginated)
  → classify document type + generate summary with Claude
  → chunk text by page → embed all chunks with Voyage AI (single batched call)
  → store chunks + embeddings in pgvector (Aurora)
  → push real-time status update to browser via WebSocket Lambda

Environment variables (set in CDK ProcessingStack):
  DATABASE_URL, AWS_REGION, S3_RAW_BUCKET, S3_PROCESSED_BUCKET,
  ANTHROPIC_API_KEY, ANTHROPIC_MODEL, VOYAGE_API_KEY,
  WEBSOCKET_LAMBDA_NAME, USE_TEXTRACT_STUB
"""
import json
import logging
import os

import anthropic
import boto3
import voyageai
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_engine = None

_CHUNK_SIZE = 800      # characters per chunk
_CHUNK_OVERLAP = 100   # overlap between adjacent chunks for context continuity


# ── Database ──────────────────────────────────────────────────────────────────

def _get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    return _engine


def _update_document(doc_id: str, fields: dict) -> None:
    engine = _get_engine()
    with Session(engine) as session:
        set_clause = ", ".join(f"{k} = :{k}" for k in fields)
        fields["doc_id"] = doc_id
        session.execute(
            text(f"UPDATE documents SET {set_clause} WHERE id = :doc_id"),
            fields,
        )
        session.commit()


# ── Textract ──────────────────────────────────────────────────────────────────

def _fetch_textract_result(job_id: str) -> dict:
    """Fetch all pages of a Textract async job result (paginated API)."""
    textract = boto3.client("textract", region_name=os.environ.get("AWS_REGION", "us-east-1"))
    blocks, next_token = [], None

    while True:
        kwargs = {"JobId": job_id}
        if next_token:
            kwargs["NextToken"] = next_token
        response = textract.get_document_text_detection(**kwargs)
        blocks.extend(response.get("Blocks", []))
        next_token = response.get("NextToken")
        if not next_token:
            break

    page_count = response.get("DocumentMetadata", {}).get("Pages", 1)
    lines = [b["Text"] for b in blocks if b.get("BlockType") == "LINE" and "Text" in b]

    # Group lines by page for chunk-level page citations
    pages: dict[int, list[str]] = {}
    for block in blocks:
        if block.get("BlockType") == "LINE" and "Text" in block:
            page = block.get("Page", 1)
            pages.setdefault(page, []).append(block["Text"])

    return {
        "page_count": page_count,
        "raw_text": "\n".join(lines),
        "pages": [{"page_number": p, "text": "\n".join(lines)} for p, lines in sorted(pages.items())],
    }


# ── Chunking + Embedding ──────────────────────────────────────────────────────

def _chunk_page(text: str, page_number: int, start_index: int) -> list[dict]:
    """Split a page's text into overlapping chunks."""
    chunks, start, idx = [], 0, start_index
    while start < len(text):
        end = min(start + _CHUNK_SIZE, len(text))
        content = text[start:end].strip()
        if content:
            chunks.append({
                "chunk_index": idx,
                "content": content,
                "page_number": page_number,
                "token_count": len(content.split()),
            })
            idx += 1
        start = end - _CHUNK_OVERLAP if end < len(text) else end
    return chunks


def _embed_texts(texts: list[str]) -> list[list[float]] | None:
    """
    Embed all chunk texts in a single Voyage AI API call.

    One batched call per document — not one call per chunk — is significantly
    faster and cheaper.
    """
    try:
        client = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
        result = client.embed([t[:8000] for t in texts], model="voyage-3", input_type="document")
        return result.embeddings
    except Exception as e:
        logger.warning("embed_failed: %s", str(e))
        return None


def _store_chunks(doc_id: str, pages: list[dict]) -> None:
    """Chunk all pages, embed in one batch, store in pgvector."""
    all_chunks, global_index = [], 0
    for page in pages:
        chunks = _chunk_page(page["text"], page["page_number"], global_index)
        all_chunks.extend(chunks)
        global_index += len(chunks)

    if not all_chunks:
        return

    embeddings = _embed_texts([c["content"] for c in all_chunks])

    with Session(_get_engine()) as session:
        session.execute(text("DELETE FROM document_chunks WHERE document_id = :doc_id"), {"doc_id": doc_id})
        for i, chunk in enumerate(all_chunks):
            embedding = embeddings[i] if embeddings and i < len(embeddings) else None
            session.execute(
                text("""
                    INSERT INTO document_chunks
                        (id, document_id, chunk_index, content, page_number, token_count, embedding_vec)
                    VALUES
                        (gen_random_uuid(), :document_id, :chunk_index, :content,
                         :page_number, :token_count, CAST(:embedding_vec AS vector))
                """),
                {
                    "document_id": doc_id,
                    "chunk_index": chunk["chunk_index"],
                    "content": chunk["content"],
                    "page_number": chunk["page_number"],
                    "token_count": chunk["token_count"],
                    "embedding_vec": str(embedding) if embedding else None,
                },
            )
        session.commit()


# ── WebSocket notification ────────────────────────────────────────────────────

def _notify_websocket(doc_id: str, status: str, doc_type: str | None, summary: str | None, page_count: int | None) -> None:
    """Invoke the WebSocket Lambda to push a status update to the browser."""
    fn_name = os.environ.get("WEBSOCKET_LAMBDA_NAME", "")
    if not fn_name:
        return
    try:
        lambda_client = boto3.client("lambda", region_name=os.environ.get("AWS_REGION", "us-east-1"))
        lambda_client.invoke(
            FunctionName=fn_name,
            InvocationType="Event",
            Payload=json.dumps({
                "requestContext": {"routeKey": "notify"},
                "doc_id": doc_id,
                "status": status,
                "doc_type": doc_type,
                "summary": summary,
                "page_count": page_count,
            }).encode(),
        )
    except Exception as e:
        logger.warning("websocket_notify_failed: %s", str(e))


# ── Lambda entry point ────────────────────────────────────────────────────────

def handler(event: dict, context: object) -> dict:
    """Triggered by SNS when Textract completes an async job."""
    use_stub = os.environ.get("USE_TEXTRACT_STUB", "true").lower() == "true"

    for sns_record in event.get("Records", []):
        message = json.loads(sns_record["Sns"]["Message"])
        doc_id = message.get("JobTag", "")
        job_id = message.get("JobId", "")
        status = message.get("Status", "")

        if status != "SUCCEEDED":
            _update_document(doc_id, {"status": "failed", "error_message": f"Textract status: {status}"})
            continue

        try:
            # 1. Fetch Textract result
            if use_stub or job_id.startswith("stub-"):
                result = {"page_count": 1, "raw_text": "Sample text", "pages": [{"page_number": 1, "text": "Sample text"}]}
            else:
                result = _fetch_textract_result(job_id)

            # 2. Classify + summarize with Claude
            from claude_service import classify_document
            claude_result = classify_document(result["raw_text"], os.environ["ANTHROPIC_API_KEY"])

            # 3. Update document to COMPLETED
            _update_document(doc_id, {
                "status": "completed",
                "page_count": result["page_count"],
                "doc_type": claude_result["doc_type"],
                "summary": claude_result["summary"],
            })

            # 4. Chunk + embed + store in pgvector
            _store_chunks(doc_id, result["pages"])

            # 5. Push real-time status to browser
            _notify_websocket(doc_id, "completed", claude_result["doc_type"], claude_result["summary"], result["page_count"])

        except Exception as e:
            logger.error("processor_failed: %s", str(e))
            _update_document(doc_id, {"status": "failed", "error_message": str(e)})

    return {"statusCode": 200}
