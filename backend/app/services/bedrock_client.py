"""
Bedrock runtime client factory.

No API key is needed: boto3 finds credentials the usual way (the Lambda or ECS task role in AWS,
or AWS_PROFILE for local development). BEDROCK_MODEL_ID holds the model to call.
"""
import os

import boto3


def get_model_id() -> str:
    return os.environ["BEDROCK_MODEL_ID"]


def get_bedrock_client():
    session = boto3.Session(
        profile_name=os.environ.get("AWS_PROFILE") or None,
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
    )
    return session.client("bedrock-runtime")
