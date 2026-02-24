from typing import Optional
from uuid import UUID
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from core.repository import BaseRepository
from app.models.dataset import Dataset


class DatasetRepository(BaseRepository[Dataset]):
    """Repository for Dataset model."""

    async def find_by_identifier(self, identifier: str) -> Optional[Dataset]:
        """Find dataset by identifier."""
        query = select(Dataset).filter(
            Dataset.identifier == identifier,
            Dataset.deleted_at.is_(None)
        )
        result = await self.session.execute(query)
        return result.scalars().first()

    async def find_by_name(self, name: str) -> Optional[Dataset]:
        """Find dataset by name (case-insensitive)."""
        query = select(Dataset).filter(
            func.lower(Dataset.name) == name.lower(),
            Dataset.deleted_at.is_(None)
        )
        result = await self.session.execute(query)
        return result.scalars().first()
    
    async def create_or_get_dataset(
        self, 
        identifier: str, 
        name: Optional[str] = None, 
        description: Optional[str] = None
    ) -> Dataset:
        """Create a new dataset or return existing one by identifier."""
        # Try to find existing dataset
        existing = await self.find_by_identifier(identifier)
        if existing:
            return existing
        
        # Create new dataset
        dataset = Dataset(
            identifier=identifier,
            name=name or identifier,
            description=description
        )
        
        self.session.add(dataset)
        await self.session.commit()
        await self.session.refresh(dataset)
        
        return dataset