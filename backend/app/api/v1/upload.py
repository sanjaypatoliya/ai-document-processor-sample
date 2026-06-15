"""
Upload endpoints — presigned S3 URL + pipeline trigger.

Two-step upload flow:
  1. POST /upload/presigned-url  → returns S3 presigned POST URL
  2. Browser uploads file directly to S3 (no FastAPI in the path)
  3. POST /upload/complete/{doc_id} → confirms upload, triggers async processing
"""
import uuid

from fastapi import APIRouter, Depends
from pydantic import BaseModel

router = APIRouter(prefix="/upload", tags=["upload"])


class PresignedUrlRequest(BaseModel):
    file_name: str
    content_type: str
    file_size: int


class PresignedUrlResponse(BaseModel):
    doc_id: str
    upload_url: str
    upload_fields: dict
    s3_key: str
    expires_in: int


@router.post("/presigned-url", response_model=PresignedUrlResponse)
async def get_presigned_url(
    request: PresignedUrlRequest,
    current_user=Depends(get_current_user),
    s3=Depends(get_s3_service),
    db=Depends(get_db),
):
    """
    Step 1 — generate a presigned POST URL for direct browser-to-S3 upload.

    The s3_key includes the user ID to ensure per-user isolation in the bucket.
    A document record is created in the DB with status=PENDING before the URL
    is returned — so the record exists when the S3 trigger fires.
    """
    doc_id = str(uuid.uuid4())
    s3_key = f"{current_user.id}/{doc_id}/{request.file_name}"

    presigned = s3.generate_presigned_post(
        bucket=settings.s3_raw_bucket,
        s3_key=s3_key,
        content_type=request.content_type,
    )

    await document_repo.create(db, {
        "id": doc_id,
        "owner_id": current_user.id,
        "file_name": request.file_name,
        "s3_key": s3_key,
        "status": "pending",
    })

    return PresignedUrlResponse(
        doc_id=doc_id,
        upload_url=presigned["upload_url"],
        upload_fields=presigned["upload_fields"],
        s3_key=s3_key,
        expires_in=300,
    )


@router.post("/complete/{doc_id}")
async def confirm_upload(
    doc_id: str,
    current_user=Depends(get_current_user),
    db=Depends(get_db),
):
    """
    Step 2 — browser calls this after the S3 upload completes.

    Updates document status to PROCESSING. The async pipeline (Lambda Orchestrator)
    is triggered by the S3 ObjectCreated event, not by this endpoint — this call
    just confirms the upload succeeded so the UI can show the correct state.
    """
    await document_repo.update(db, doc_id, current_user.id, {"status": "processing"})
    return {"doc_id": doc_id, "status": "processing"}
