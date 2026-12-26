# AI Document Processor — RAG Pipeline on AWS

Upload any document (PDF, invoice, contract, image) → Amazon Textract extracts text → Claude classifies and summarizes → chat with your documents using natural language — powered by **Claude on Amazon Bedrock**, **Amazon Textract**, and a **RAG pipeline** backed by Voyage AI embeddings and pgvector on Aurora Serverless.

> **Note:** This repository contains sample code illustrating the key architectural patterns. Read the full technical deep-dive on the blog: [Building an AI Document Processor with RAG, pgvector, and AWS](https://sanjaypatoliya.com/blog/ai-document-processor-aws)

---

## Architecture

```
Browser
  │
  ▼
CloudFront (HTTPS)
  ├── /* ──────────────► S3 (React static files)
  └── /api/v1/* ───────► ALB
                           │
                           ▼
                      ECS Fargate (FastAPI)
                       Cognito JWT auth
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
         S3 Upload      RAG Chat    WebSocket
        (presigned)     pgvector      status
              │            │            │
              ▼            ▼            ▼
          S3 trigger    Bedrock    API Gateway
              │          Claude     WebSocket
              ▼
       Lambda Orchestrator
              │
       Amazon Textract
         (OCR + tables)
              │
       Lambda Processor
              │
      ┌───────┴────────┐
      ▼                ▼
   Claude           pgvector
(classify +        (chunks +
 summarize)       embeddings)
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 18 + TypeScript + Vite + TailwindCSS |
| Backend | FastAPI (Python 3.12) + SQLAlchemy async |
| AI | Claude on Amazon Bedrock (`us.anthropic.claude-sonnet-4-6`) |
| Embeddings | Voyage AI (`voyage-3`) |
| OCR | Amazon Textract |
| Vector Search | pgvector (Aurora PostgreSQL Serverless v2) |
| Auth | AWS Cognito + JWT |
| Real-time | API Gateway WebSocket |
| Hosting | ECS Fargate + ALB + CloudFront |
| IaC | AWS CDK (Python) — 8 stacks |

---

## AWS Services Used

| Service | Purpose |
|---|---|
| ECS Fargate | Serverless container hosting for FastAPI |
| Application Load Balancer | Routes traffic to ECS tasks |
| CloudFront | CDN + HTTPS termination |
| S3 | Document storage with presigned URLs |
| Amazon Textract | OCR, table extraction, form parsing |
| AWS Lambda | Async processing pipeline |
| Amazon SQS + SNS | Decoupled processing with dead letter queues |
| API Gateway WebSocket | Real-time processing status |
| Aurora Serverless v2 + pgvector | Vector embeddings + document metadata |
| ElastiCache Redis | Rate limiting and response caching |
| AWS Cognito | JWT authentication |
| SSM Parameter Store | Secure storage for the Voyage AI key |
| AWS CDK (Python) | Full infrastructure as code |

---

## Sample Files

| File | What it shows |
|---|---|
| `backend/app/services/rag_service.py` | Voyage AI embeddings (with retry/backoff) + similarity-threshold pgvector search + streaming Claude answer |
| `backend/app/services/claude_service.py` | Document classification and summarization with Claude |
| `backend/app/services/s3_service.py` | Presigned POST URL for direct browser-to-S3 upload |
| `backend/app/core/security.py` | Cognito JWT verification with JWKS caching |
| `backend/app/api/v1/upload.py` | Upload endpoint — presigned URL + pipeline trigger |
| `backend/lambdas/processor/handler.py` | Lambda: Textract → Claude → Voyage AI → pgvector → WebSocket |
| `backend/scripts/eval_retrieval.py` | Retrieval-quality eval: golden dataset + recall scoring behind the similarity-threshold tuning |
| `infrastructure/stacks/processing_stack.py` | CDK: Lambda Orchestrator + Processor + SNS/SQS wiring |
| `infrastructure/stacks/database_stack.py` | CDK: Aurora Serverless v2 with pgvector extension |

---

## CDK Stacks (8 total)

| Stack | Description |
|---|---|
| `DocuAI-Network` | VPC, 2 AZs, NAT Gateway |
| `DocuAI-Storage` | S3 buckets, SQS queue + DLQ |
| `DocuAI-Auth` | Cognito User Pool + App Client |
| `DocuAI-Database` | Aurora Serverless v2 + pgvector |
| `DocuAI-Processing` | Lambda Orchestrator + Processor |
| `DocuAI-WebSocket` | API Gateway WebSocket + Lambda handler |
| `DocuAI-Compute` | ECS Fargate + ALB |
| `DocuAI-Monitoring` | CloudWatch dashboards + alarms |

---

## Blog Post

Full technical deep-dive — architecture decisions, code walkthrough, and 7 lessons learned:

👉 [sanjaypatoliya.com/blog/ai-document-processor-aws](https://sanjaypatoliya.com/blog/ai-document-processor-aws)

---

## Claude on Bedrock

Claude is called through the Bedrock Converse API, so there is no Anthropic API key to store. Before deploying:

1. In the Bedrock console, enable model access for the Claude model you want.
2. Set `BEDROCK_MODEL_ID` (for example `us.anthropic.claude-sonnet-4-6`). The CDK stack reads it, passes it to the Lambda, and builds the IAM permission from it.
3. The Lambda role needs `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream` on two things: the inference profile in your account, and the underlying foundation model in every region the profile routes to. The stack in `infrastructure/stacks/processing_stack.py` adds both.

How the switch went, and what broke: [Anthropic API to Amazon Bedrock](https://sanjaypatoliya.com/blog/anthropic-api-to-bedrock-migration)

---

## Version History

The `main` branch splits text with a recursive chunker (paragraph, then sentence, then word, packed into chunks of up to 800 characters) and calls Claude on Amazon Bedrock.

The original version used fixed 800-character chunks with a 100-character overlap, and called Claude through the Anthropic API. It is kept as a tag, and the older blog posts describe it:

👉 [v1-fixed-chunking-anthropic](https://github.com/sanjaypatoliya/ai-document-processor-sample/tree/v1-fixed-chunking-anthropic)

---

## Author

**Sanjay Patoliya** — AWS Certified engineer with 8 AWS certifications building production-ready AI systems on AWS.

- Portfolio: [sanjaypatoliya.com](https://sanjaypatoliya.com)
- LinkedIn: [linkedin.com/in/sanjaykumar-patoliya-b234a287](https://linkedin.com/in/sanjaykumar-patoliya-b234a287/)
- GitHub: [github.com/sanjaypatoliya](https://github.com/sanjaypatoliya)
- Email: hello@sanjaypatoliya.com
