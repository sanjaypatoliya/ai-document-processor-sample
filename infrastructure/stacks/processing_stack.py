"""
ProcessingStack — Lambda Orchestrator + Lambda Processor + SNS/SQS wiring.

Orchestrator Lambda: triggered by S3 ObjectCreated → starts async Textract job
Processor Lambda:   triggered by Textract SNS completion → Claude + pgvector + WebSocket
"""
from aws_cdk import Duration, Stack
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_lambda_event_sources as lambda_event_sources
from aws_cdk import aws_s3_notifications as s3n
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sns_subscriptions as sns_subs
from aws_cdk import aws_ssm as ssm
from constructs import Construct

from stacks.bedrock_config import BEDROCK_FOUNDATION_MODEL_ID, BEDROCK_MODEL_ID


class ProcessingStack(Stack):
    def __init__(self, scope: Construct, id: str, props, **kwargs) -> None:
        super().__init__(scope, id, **kwargs)

        # SNS topic — Textract publishes completion events here
        textract_topic = sns.Topic(self, "TextractTopic")

        # ── Orchestrator Lambda ───────────────────────────────────────────────
        # Triggered by S3 ObjectCreated on the raw bucket
        # Starts an async Textract job and updates document status to PROCESSING
        orchestrator = lambda_.Function(
            self, "Orchestrator",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="handler.handler",
            code=lambda_.Code.from_asset("../backend/lambdas/orchestrator"),
            timeout=Duration.seconds(30),
            environment={
                "AWS_REGION_NAME": self.region,
                "TEXTRACT_SNS_TOPIC_ARN": textract_topic.topic_arn,
                "TEXTRACT_ROLE_ARN": props.textract_role.role_arn,
                "USE_TEXTRACT_STUB": "false",
            },
        )

        # S3 trigger → Orchestrator Lambda
        props.raw_bucket.add_event_notification(
            s3n.EventType.OBJECT_CREATED,
            s3n.LambdaDestination(orchestrator),
        )

        # Permissions
        props.raw_bucket.grant_read(orchestrator)
        orchestrator.add_to_role_policy(iam.PolicyStatement(
            actions=["textract:StartDocumentTextDetection"],
            resources=["*"],
        ))

        # ── Processor Lambda ──────────────────────────────────────────────────
        # Triggered by Textract SNS when job completes
        # Fetches Textract result → Claude classify → Voyage embed → pgvector store → WebSocket push
        voyage_key = ssm.StringParameter.from_secure_string_parameter_attributes(
            self, "VoyageKey", parameter_name="/docuai/voyage-api-key"
        )

        processor = lambda_.Function(
            self, "Processor",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="handler.handler",
            code=lambda_.Code.from_asset("../backend/lambdas/processor"),
            timeout=Duration.minutes(5),   # Textract fetch + Claude + embeddings can take 2-3 min
            memory_size=1024,
            environment={
                "AWS_REGION_NAME": self.region,
                "S3_RAW_BUCKET": props.raw_bucket.bucket_name,
                "S3_PROCESSED_BUCKET": props.processed_bucket.bucket_name,
                "BEDROCK_MODEL_ID": BEDROCK_MODEL_ID,
                "WEBSOCKET_LAMBDA_NAME": props.ws_lambda.function_name,
                "USE_TEXTRACT_STUB": "false",
            },
            secrets={
                "VOYAGE_API_KEY": lambda_.Secret.from_ssm_parameter(voyage_key),
            },
        )

        # Textract SNS → Processor Lambda
        processor.add_event_source(
            lambda_event_sources.SnsEventSource(textract_topic)
        )

        # Permissions
        props.raw_bucket.grant_read(processor)
        props.processed_bucket.grant_write(processor)
        props.ws_lambda.grant_invoke(processor)
        processor.add_to_role_policy(iam.PolicyStatement(
            actions=["textract:GetDocumentTextDetection"],
            resources=["*"],
        ))
        # Claude via Bedrock: the inference profile in this account plus the underlying
        # foundation model in whichever region it routes to. No API key involved.
        processor.add_to_role_policy(iam.PolicyStatement(
            actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
            resources=[
                f"arn:aws:bedrock:{self.region}:{self.account}:inference-profile/{BEDROCK_MODEL_ID}",
                f"arn:aws:bedrock:*::foundation-model/{BEDROCK_FOUNDATION_MODEL_ID}",
            ],
        ))
