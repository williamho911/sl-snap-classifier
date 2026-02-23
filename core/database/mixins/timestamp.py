# pylint: skip-file

from sqlalchemy import Column, DateTime, func, text
from sqlalchemy.ext.declarative import declared_attr

from core.utils.datetime import utcnow


class TimestampMixin:
    @declared_attr
    def created_at(cls):
        return Column(DateTime, default=utcnow, nullable=False)

    @declared_attr
    def updated_at(cls):
        return Column(
            DateTime,
            default=utcnow,
            onupdate=utcnow,
            nullable=False,
        )
