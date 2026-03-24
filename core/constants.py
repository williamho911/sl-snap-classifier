"""Shared constants used by both API and Celery worker layers."""

DEFAULT_TENANT_SLUG = "default"

CLASSIFICATION_ALLOWED_MODELS = {
    "cmrs-classifier",
    "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-flash-lite",
    "gemini/gemini-3-flash-preview",
}
