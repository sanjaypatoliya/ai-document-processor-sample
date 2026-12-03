"""
Retrieval-quality eval — the methodology behind the similarity-threshold tuning
described in the retrieval-quality-tuning blog post.

Seeds a small, deliberately confusable document corpus (pairs that share vocabulary/
topic but differ in the one specific fact each query asks about) plus unrelated
distractor documents, then compares a flat top-k baseline against a similarity-
threshold variant on the same ground-truth queries. A query counts as a "hit" if the
expected fact substring appears in any retrieved chunk's content — not by chunk index,
since chunk boundaries are an implementation detail.

Real result from running this against the full pipeline: baseline recall was 10/10 but
returned a flat 8 chunks/query, most of it noise (real hits scored ~0.68-0.75 similarity,
the noise floor was ~0.1-0.27). Filtering by similarity >= 0.3 kept recall at 10/10 while
cutting retrieved chunks to an average of 3.2/query — ~60% less irrelevant context, same
accuracy. Full write-up with the real numbers and the ceiling-effect bug caught along the
way: https://sanjaypatoliya.com/blog/rag-retrieval-quality-tuning

This is a trimmed, self-contained version of the real eval script for illustration.
`chunk_page`/`embed_texts` are passed in as plain callables here (the real versions are
the pure helpers shown in handler.py) rather than imported, and there's no user/document
ORM setup, so this file reads on its own without the rest of the app.
"""
import time
import uuid
from dataclasses import dataclass
from typing import Awaitable, Callable

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass
class EvalDoc:
    title: str
    pages: list[str]


@dataclass
class EvalQuery:
    query: str
    expect_fact: str
    doc_title: str  # for diagnostics only


EVAL_DOCS: list[EvalDoc] = [
    EvalDoc(
        title="eval__atlas_q3_infra_report",
        pages=[
            "The Q3 migration reduced monthly compute spend from $58,900 to $31,500 after "
            "moving the checkout service to Kubernetes. The finance team expects an "
            "additional 10% reduction in Q4 once reserved instances are purchased.",
            "On August 14th, the checkout service experienced a 12-minute outage caused by "
            "a misconfigured autoscaling policy that capped replicas at 2 during a traffic "
            "spike. The incident was resolved by manually raising the replica ceiling to 20.",
        ],
    ),
    EvalDoc(
        title="eval__atlas_q2_infra_report",
        pages=[
            "The Q2 migration reduced monthly compute spend from $72,300 to $58,900 after "
            "moving the checkout service to Kubernetes. Most of the savings came from "
            "consolidating three staging clusters into one.",
            "On May 3rd, the checkout service experienced a 40-minute outage caused by "
            "database connection pool exhaustion during a flash sale. The team added "
            "connection pooling limits and a circuit breaker afterward.",
        ],
    ),
    EvalDoc(
        title="eval__borealis_vendor_contract",
        pages=[
            "Borealis Logistics Inc. agreed to a 24-month contract at $18,500 per month for "
            "warehouse automation services, with a termination clause requiring 90 days "
            "written notice.",
            "The contract includes a service-level commitment of 99.5% uptime for the "
            "inventory tracking API, with a 5% monthly credit for each full percentage "
            "point below that threshold.",
        ],
    ),
    EvalDoc(
        title="eval__borealis_renewal_notes",
        pages=[
            "During the renewal call on October 2nd, Borealis proposed raising the monthly "
            "rate to $21,000 in exchange for extending the uptime SLA to 99.9%.",
            "Internal notes flagged that the proposed rate exceeds the budget approval of "
            "$19,500 set by finance for FY27, so procurement is countering at $19,800 with "
            "a 99.7% SLA instead.",
        ],
    ),
    EvalDoc(
        title="eval__remote_work_policy",
        pages=[
            "Employees working remotely more than 3 days per week must complete a "
            "home-office safety checklist annually and submit it to HR by January 31st.",
            "International remote work beyond 30 consecutive days requires pre-approval "
            "from both HR and the tax compliance team due to permanent-establishment risk.",
        ],
    ),
]

# Distractor documents: unrelated topics, no associated queries. Their only purpose is
# to dilute the corpus so a flat top-8 is a real subset of the chunk pool rather than
# ~80% of it — with only the 5 docs above (10 chunks total), baseline recall was a
# meaningless 100%: there was no selection pressure when top-8 returns most of the
# entire corpus. This is exactly the "too-easy eval" trap worth watching for: a dataset
# that's too small for your top-k makes the number lie before you've tuned anything.
EVAL_DISTRACTOR_DOCS: list[EvalDoc] = [
    EvalDoc(
        title="eval__distractor_q1_marketing_campaign",
        pages=[
            "The Q1 'Spring Launch' campaign generated 4,200 marketing qualified leads "
            "across paid search and social channels, a 15% increase over Q4. Click-through "
            "rate on the hero ad creative averaged 2.3%, above the 1.8% target.",
            "Budget allocation favored paid social (55%) over search (30%) and email (15%) "
            "this quarter. The creative team is testing three new video ad variants for the "
            "Q2 'Summer Refresh' campaign.",
        ],
    ),
    EvalDoc(
        title="eval__distractor_hvac_maintenance_contract",
        pages=[
            "Coastal Mechanical Services will provide quarterly HVAC inspection and filter "
            "replacement for the downtown office under a 12-month contract beginning "
            "February 1st, with emergency repair calls billed separately at $145/hour.",
            "The contract requires 48 hours notice for non-emergency service visits and "
            "includes one annual deep-clean of all rooftop condenser units before the "
            "summer cooling season.",
        ],
    ),
    EvalDoc(
        title="eval__distractor_benefits_enrollment_guide",
        pages=[
            "Open enrollment for health, dental, and vision plans runs from November 1st "
            "through November 15th. Employees who do not actively enroll will be defaulted "
            "to the previous year's PPO plan at the new premium rate.",
            "The 401(k) employer match increases to 4% starting next plan year, up from 3%, "
            "and the health savings account contribution limit for family coverage rises to "
            "$8,300.",
        ],
    ),
    EvalDoc(
        title="eval__distractor_vendor_security_assessment",
        pages=[
            "CloudStore Inc.'s SOC 2 Type II report showed no material exceptions in the "
            "access control or change management domains. The assessment noted that "
            "multi-factor authentication is enforced for all administrative accounts.",
            "One minor finding recommended rotating the vendor's root API credentials on a "
            "90-day cycle rather than the current 180-day cycle; CloudStore has committed to "
            "implementing this by their next audit cycle.",
        ],
    ),
    EvalDoc(
        title="eval__distractor_q3_sales_pipeline_report",
        pages=[
            "The enterprise sales pipeline closed Q3 with $2.1M in weighted pipeline value "
            "across 34 open opportunities, with the largest single opportunity ($310K) "
            "expected to close in early Q4.",
            "Average sales cycle length increased to 97 days from 82 days in Q2, attributed "
            "to longer procurement review cycles among mid-market accounts.",
        ],
    ),
    EvalDoc(
        title="eval__distractor_data_retention_policy",
        pages=[
            "Customer support transcripts are retained for 24 months before automatic "
            "deletion, while billing records are retained for 7 years to satisfy tax and "
            "audit requirements.",
            "Employees may request early deletion of non-essential internal documents "
            "through the records management portal, subject to a 30-day legal hold review.",
        ],
    ),
    EvalDoc(
        title="eval__distractor_conference_room_booking_guidelines",
        pages=[
            "Conference rooms larger than 10 seats require approval from the office manager "
            "for bookings longer than 4 hours, and recurring weekly bookings are limited to "
            "a maximum of two per team.",
            "No-show bookings (rooms reserved but unused for more than 15 minutes past start "
            "time) are automatically released back into the shared booking pool.",
        ],
    ),
    EvalDoc(
        title="eval__distractor_supplier_payment_terms",
        pages=[
            "Acme Parts Co. invoices are due Net 45 from receipt, with a 2% early payment "
            "discount available if paid within 10 days. Late payments accrue 1.5% monthly "
            "interest after a 10-day grace period.",
            "Acme Parts has requested moving to Net 30 terms starting next fiscal year, "
            "citing their own supplier payment obligations upstream.",
        ],
    ),
    EvalDoc(
        title="eval__distractor_it_asset_disposal_procedure",
        pages=[
            "All decommissioned laptops and drives must be wiped using the approved DoD "
            "5220.22-M standard and logged in the asset management system before physical "
            "disposal or recycling.",
            "Devices containing data classified as confidential or higher require a "
            "second-person verification of the wipe before leaving company premises.",
        ],
    ),
    EvalDoc(
        title="eval__distractor_customer_support_sla_tiers",
        pages=[
            "Tier 1 (Standard) support guarantees a 24-hour first response time during "
            "business days; Tier 2 (Priority) guarantees 4 hours; Tier 3 (Enterprise) "
            "guarantees 1 hour with 24/7 coverage.",
            "SLA credits are issued automatically when a first-response breach is detected, "
            "equal to 5% of the monthly subscription fee per breached ticket, capped at 50% "
            "of that month's fee.",
        ],
    ),
]

EVAL_QUERIES: list[EvalQuery] = [
    EvalQuery("How much did monthly compute spend drop to after the Q3 Kubernetes migration?",
              "31,500", "eval__atlas_q3_infra_report"),
    EvalQuery("What caused the checkout service outage on August 14th and how long did it last?",
              "12-minute outage", "eval__atlas_q3_infra_report"),
    EvalQuery("What was the compute spend before the Q2 migration?",
              "72,300", "eval__atlas_q2_infra_report"),
    EvalQuery("What caused the May 3rd checkout outage?",
              "40-minute outage", "eval__atlas_q2_infra_report"),
    EvalQuery("What is the monthly rate in the original Borealis logistics contract?",
              "18,500 per month", "eval__borealis_vendor_contract"),
    EvalQuery("What uptime SLA does the original Borealis contract commit to?",
              "99.5% uptime", "eval__borealis_vendor_contract"),
    EvalQuery("What monthly rate did Borealis propose during the renewal negotiation?",
              "21,000", "eval__borealis_renewal_notes"),
    EvalQuery("What counter-offer is procurement making on the Borealis renewal?",
              "19,800", "eval__borealis_renewal_notes"),
    EvalQuery("By what date must remote employees submit their home-office safety checklist?",
              "January 31st", "eval__remote_work_policy"),
    EvalQuery("What risk requires HR and tax approval for long international remote work?",
              "permanent-establishment risk", "eval__remote_work_policy"),
]


# --- seeding -------------------------------------------------------

async def seed_documents(
    db: AsyncSession,
    owner_id: uuid.UUID,
    chunk_page: Callable[[str, int, int], list[dict]],
    embed_texts: Callable[[list[str]], list[list[float]]],
) -> None:
    """
    Chunk + embed each eval doc and insert into document_chunks. `chunk_page` and
    `embed_texts` are the same pure helpers shown in handler.py, passed in here rather
    than imported so this file has no dependency on the rest of the app.
    """
    for doc in EVAL_DOCS + EVAL_DISTRACTOR_DOCS:
        document_id = uuid.uuid4()
        all_chunks: list[dict] = []
        next_index = 0
        for page_num, page_text in enumerate(doc.pages, start=1):
            page_chunks = chunk_page(page_text, page_num, next_index)
            all_chunks.extend(page_chunks)
            next_index += len(page_chunks)

        embeddings = embed_texts([c["content"] for c in all_chunks])

        for chunk, embedding in zip(all_chunks, embeddings, strict=True):
            await db.execute(
                text("""
                    INSERT INTO document_chunks
                        (id, document_id, chunk_index, content, page_number, token_count, embedding_vec)
                    VALUES
                        (gen_random_uuid(), :document_id, :chunk_index, :content,
                         :page_number, :token_count, CAST(:embedding_vec AS vector))
                """),
                {
                    "document_id": str(document_id),
                    "chunk_index": chunk["chunk_index"],
                    "content": chunk["content"],
                    "page_number": chunk["page_number"],
                    "token_count": chunk["token_count"],
                    "embedding_vec": str(embedding),
                },
            )
    await db.commit()


# --- retrieval variants -------------------------------------------------------

async def retrieve_baseline(db: AsyncSession, owner_id: str, embedding: list[float], top_k: int = 8) -> list[dict]:
    """Flat top-k by cosine similarity — what the pipeline did before this experiment."""
    result = await db.execute(
        text("""
            SELECT dc.content, 1 - (dc.embedding_vec <=> CAST(:embedding AS vector)) AS similarity
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE d.owner_id = CAST(:owner_id AS uuid) AND dc.embedding_vec IS NOT NULL
            ORDER BY dc.embedding_vec <=> CAST(:embedding AS vector)
            LIMIT :top_k
        """),
        {"owner_id": owner_id, "embedding": str(embedding), "top_k": top_k},
    )
    return [{"content": r.content, "similarity": float(r.similarity)} for r in result]


async def retrieve_with_threshold(
    db: AsyncSession,
    owner_id: str,
    embedding: list[float],
    threshold: float = 0.3,
    pool_size: int = 20,
    top_k: int = 8,
) -> list[dict]:
    """Widen the candidate pool, then filter by similarity — the variant that won."""
    result = await db.execute(
        text("""
            SELECT content, similarity FROM (
                SELECT dc.content,
                       1 - (dc.embedding_vec <=> CAST(:embedding AS vector)) AS similarity
                FROM document_chunks dc
                JOIN documents d ON dc.document_id = d.id
                WHERE d.owner_id = CAST(:owner_id AS uuid) AND dc.embedding_vec IS NOT NULL
                ORDER BY dc.embedding_vec <=> CAST(:embedding AS vector)
                LIMIT :pool_size
            ) pool
            WHERE similarity >= :threshold
            ORDER BY similarity DESC
            LIMIT :top_k
        """),
        {
            "owner_id": owner_id, "embedding": str(embedding),
            "pool_size": pool_size, "threshold": threshold, "top_k": top_k,
        },
    )
    return [{"content": r.content, "similarity": float(r.similarity)} for r in result]


# --- scoring / reporting -------------------------------------------------------

async def run_eval(
    label: str,
    retrieve_fn: Callable[[list[float]], Awaitable[list[dict]]],
    embed_question: Callable[[str], Awaitable[list[float]]],
) -> dict:
    """Score recall@k by fact-substring match — not by chunk index, which is an
    implementation detail that shouldn't make or break a 'correct' retrieval."""
    per_query = []
    for q in EVAL_QUERIES:
        t0 = time.perf_counter()
        embedding = await embed_question(q.query)
        chunks = await retrieve_fn(embedding)
        elapsed = time.perf_counter() - t0
        hit = any(q.expect_fact.lower() in c["content"].lower() for c in chunks)
        per_query.append({
            "query": q.query, "hit": hit,
            "num_results": len(chunks), "latency_s": round(elapsed, 3),
        })

    hits = sum(1 for p in per_query if p["hit"])
    total = len(per_query)
    return {
        "label": label,
        "recall": hits / total,
        "hits": hits,
        "total": total,
        "zero_result_queries": sum(1 for p in per_query if p["num_results"] == 0),
        "avg_results": round(sum(p["num_results"] for p in per_query) / total, 1),
        "per_query": per_query,
    }


def print_report(all_results: dict[str, dict]) -> None:
    for label, summary in all_results.items():
        print(
            f"{label}: recall {summary['hits']}/{summary['total']} ({summary['recall']:.0%}), "
            f"avg results/query: {summary['avg_results']}, "
            f"zero-result queries: {summary['zero_result_queries']}"
        )
