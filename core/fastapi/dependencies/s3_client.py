from core.services.s3_client import S3Client


def get_s3_client() -> S3Client:
    """Dependency to get S3 client instance."""
    return S3Client()