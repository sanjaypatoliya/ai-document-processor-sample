"""
Claude service — document classification and summarization (Claude on Amazon Bedrock).

Given extracted text from Textract, Claude returns:
  - doc_type: one of invoice, contract, receipt, report, form, letter, resume, other
  - summary: 2-3 sentence description of the document content and purpose
"""
import json
import re

from app.services.bedrock_client import get_bedrock_client, get_model_id

KNOWN_DOC_TYPES = [
    "invoice", "contract", "receipt", "report",
    "form", "letter", "resume", "medical_record", "legal_document", "other",
]

_CLASSIFY_PROMPT = """\
You are a document classification assistant. Given the extracted text from a document,
classify it and provide a summary.

Respond ONLY with valid JSON in this exact format (no markdown, no extra text):
{{
  "doc_type": "<one of: {doc_types}>",
  "summary": "<2-3 sentence summary of the document content and purpose>"
}}

Document text:
{text}
"""


def classify_document(raw_text: str) -> dict:
    """
    Classify document type and generate a summary using Claude.

    Truncates input to 8000 chars — enough for classification without
    burning through the full context window on long documents.
    """
    text_sample = raw_text[:8000]
    if len(raw_text) > 8000:
        text_sample += "\n[... document truncated for analysis ...]"

    prompt = _CLASSIFY_PROMPT.format(
        doc_types=", ".join(KNOWN_DOC_TYPES),
        text=text_sample,
    )

    client = get_bedrock_client()
    response = client.converse(
        modelId=get_model_id(),
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 512},
    )
    raw_response = response["output"]["message"]["content"][0]["text"].strip()

    return _parse_claude_response(raw_response)


def _parse_claude_response(raw_response: str) -> dict:
    """Parse Claude's JSON response, with fallback extraction if formatting is off."""
    try:
        try:
            data = json.loads(raw_response)
        except json.JSONDecodeError:
            # Extract JSON object if Claude wrapped it in markdown or added extra text
            match = re.search(r'\{.*\}', raw_response, re.DOTALL)
            if not match:
                raise
            data = json.loads(match.group(0))

        doc_type = data.get("doc_type", "other")
        if doc_type not in KNOWN_DOC_TYPES:
            doc_type = "other"

        return {
            "doc_type": doc_type,
            "summary": data.get("summary", "").strip(),
        }
    except (json.JSONDecodeError, AttributeError):
        return {"doc_type": "other", "summary": "Document processed but classification failed."}
