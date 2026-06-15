"""
DatabaseStack — Aurora Serverless v2 (PostgreSQL 15) with pgvector extension.

Aurora Serverless v2 scales to zero when idle — ideal for a document Q&A
workload with bursty traffic. pgvector enables cosine similarity search
directly in PostgreSQL without a separate vector database.

retention_policy=RETAIN ensures the database is never accidentally deleted
on `cdk destroy`.
"""
from aws_cdk import RemovalPolicy, Stack
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_rds as rds
from aws_cdk import aws_ssm as ssm
from constructs import Construct


class DatabaseStack(Stack):
    def __init__(self, scope: Construct, id: str, props, **kwargs) -> None:
        super().__init__(scope, id, **kwargs)

        # Security group — only allow inbound from ECS and Lambda security groups
        db_sg = ec2.SecurityGroup(self, "DatabaseSG", vpc=props.vpc)
        db_sg.add_ingress_rule(props.compute_sg, ec2.Port.tcp(5432), "ECS Fargate")
        db_sg.add_ingress_rule(props.lambda_sg, ec2.Port.tcp(5432), "Lambda functions")

        # Aurora Serverless v2 — PostgreSQL 15 with pgvector
        cluster = rds.DatabaseCluster(
            self, "Database",
            engine=rds.DatabaseClusterEngine.aurora_postgres(
                version=rds.AuroraPostgresEngineVersion.VER_15_4
            ),
            serverless_v2_min_capacity=0.5,   # scales down to 0.5 ACU when idle
            serverless_v2_max_capacity=4,      # scales up to 4 ACU under load
            writer=rds.ClusterInstance.serverless_v2("Writer"),
            vpc=props.vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            security_groups=[db_sg],
            default_database_name="docuai",
            removal_policy=RemovalPolicy.RETAIN,  # never deleted on cdk destroy
        )

        # Store connection string in SSM — injected into ECS and Lambda at runtime
        ssm.StringParameter(
            self, "DatabaseUrl",
            parameter_name="/docuai/database-url",
            string_value=(
                f"postgresql+asyncpg://{cluster.secret.secret_value_from_json('username').unsafe_unwrap()}"
                f":{cluster.secret.secret_value_from_json('password').unsafe_unwrap()}"
                f"@{cluster.cluster_endpoint.hostname}:5432/docuai"
            ),
        )

        self.cluster = cluster
        self.db_sg = db_sg
