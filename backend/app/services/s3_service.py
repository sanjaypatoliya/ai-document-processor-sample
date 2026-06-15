"""
S3 service — presigned URLs for direct browser-to-S3 uploads and document reads.

Using presigned POST URLs means the binary file never passes through FastAPI —
the browser uploads directly to S3, reducing latency and server load.
"""
import boto3


def generate_presigned_post(
    bucket: str,
    s3_key: str,
    content_type: str,
    expires_in: int = 300,
) -> dict:
    """
    Generate a presigned POST URL for direct browser-to-S3 upload.

    Returns upload_url and upload_fields — both are required by the browser
    to construct the multipart POST request.
    """
    s3_client = boto3.client("s3")
    response = s3_client.generate_presigned_post(
        Bucket=bucket,
        Key=s3_key,
        Fields={"Content-Type": content_type},
        Conditions=[{"Content-Type": content_type}],
        ExpiresIn=expires_in,
    )
    return {
        "upload_url": response["url"],
        "upload_fields": response["fields"],
    }


def generate_presigned_get(
    bucket: str,
    s3_key: str,
    expires_in: int = 300,
) -> str:
    """Generate a presigned GET URL to render a document in the browser."""
    s3_client = boto3.client("s3")
    return s3_client.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": s3_key},
        ExpiresIn=expires_in,
    )


def delete_object(bucket: str, s3_key: str) -> None:
    """Delete a document from S3."""
    s3_client = boto3.client("s3")
    s3_client.delete_object(Bucket=bucket, Key=s3_key)


def object_exists(bucket: str, s3_key: str) -> bool:
    """Check if an object exists in S3."""
    s3_client = boto3.client("s3")
    try:
        s3_client.head_object(Bucket=bucket, Key=s3_key)
        return True
    except s3_client.exceptions.ClientError:
        return False
