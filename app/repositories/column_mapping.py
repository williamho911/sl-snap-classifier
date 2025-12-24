from typing import Optional, List
from uuid import UUID
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.repository import BaseRepository
from app.models.column_mapping import ColumnMapping


class ColumnMappingRepository(BaseRepository[ColumnMapping]):
    """Repository for ColumnMapping model."""

    async def find_by_document_id(self, document_id: str) -> Optional[ColumnMapping]:
        """Find column mapping by document ID."""
        query = select(ColumnMapping).filter(
            ColumnMapping.document_id == document_id
        ).order_by(ColumnMapping.created_at.desc())
        result = await self.session.execute(query)
        return result.scalars().first()

    async def find_confirmed_by_document_id(self, document_id: str) -> Optional[ColumnMapping]:
        """Find confirmed column mapping by document ID."""
        query = select(ColumnMapping).filter(
            ColumnMapping.document_id == document_id,
            ColumnMapping.is_confirmed == True
        ).order_by(ColumnMapping.created_at.desc())
        result = await self.session.execute(query)
        return result.scalars().first()

    async def create_mapping(
        self,
        document_id: str,
        s3_key: str,
        mapping: dict,
        filename: Optional[str] = None,
        auto_detected: Optional[dict] = None,
        total_rows: Optional[str] = None,
        total_columns: Optional[str] = None,
        created_by: Optional[str] = None,
        is_confirmed: bool = False
    ) -> ColumnMapping:
        """Create a new column mapping."""
        column_mapping = ColumnMapping(
            document_id=document_id,
            s3_key=s3_key,
            mapping=mapping,
            filename=filename,
            auto_detected=auto_detected,
            total_rows=total_rows,
            total_columns=total_columns,
            created_by=created_by,
            is_confirmed=is_confirmed
        )

        self.session.add(column_mapping)
        await self.session.commit()
        await self.session.refresh(column_mapping)

        return column_mapping

    async def update_mapping(
        self,
        mapping_id: UUID,
        column_mapping: dict,
        is_confirmed: bool = False
    ) -> Optional[ColumnMapping]:
        """Update an existing column mapping."""
        existing = await self.get(mapping_id)
        if not existing:
            return None

        existing.mapping = column_mapping
        existing.is_confirmed = is_confirmed

        await self.session.commit()
        await self.session.refresh(existing)

        return existing

    async def confirm_mapping(self, mapping_id: UUID) -> Optional[ColumnMapping]:
        """Confirm a column mapping."""
        existing = await self.get(mapping_id)
        if not existing:
            return None

        existing.is_confirmed = True

        await self.session.commit()
        await self.session.refresh(existing)

        return existing

    async def get_all_by_document_id(self, document_id: str) -> List[ColumnMapping]:
        """Get all column mappings for a document."""
        query = select(ColumnMapping).filter(
            ColumnMapping.document_id == document_id
        ).order_by(ColumnMapping.created_at.desc())
        result = await self.session.execute(query)
        return result.scalars().all()

    async def delete_by_document_id(self, document_id: str) -> int:
        """Delete all column mappings for a document."""
        mappings = await self.get_all_by_document_id(document_id)
        count = len(mappings)
        for mapping in mappings:
            await self.session.delete(mapping)
        await self.session.commit()
        return count
