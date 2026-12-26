"""Shared Bedrock model settings for the ECS API and the processor Lambda.

BEDROCK_MODEL_ID is required: set it in backend/.env (app.py loads that file before
the stacks are imported; a variable already exported in the shell wins). There is
deliberately no default here, so a deploy can never silently pick a model. See
backend/.env.example for the value to use. To switch Claude models, change it
there and redeploy — the IAM permission and both services follow.
"""

import os

# Cross-region inference profile ID passed to the Converse API.
BEDROCK_MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "")
if not BEDROCK_MODEL_ID:
    raise RuntimeError(
        "BEDROCK_MODEL_ID is not set. Set it in backend/.env (see .env.example), "
        "e.g. BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-6"
    )

# The underlying foundation model the profile routes to (used in IAM ARNs):
# the profile ID without its routing prefix, e.g. "us.anthropic.claude-x" ->
# "anthropic.claude-x". An ID that already starts with "anthropic." is unchanged.
_parts = BEDROCK_MODEL_ID.split(".", 1)
BEDROCK_FOUNDATION_MODEL_ID = (
    BEDROCK_MODEL_ID if _parts[0] == "anthropic" else _parts[1]
)
