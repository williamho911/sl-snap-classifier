import datetime


def utcnow() -> datetime.datetime:
    """
    Returns the current time in UTC as a naive datetime (no tzinfo).
    Compatible with 'TIMESTAMP WITHOUT TIME ZONE' columns.
    """
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
