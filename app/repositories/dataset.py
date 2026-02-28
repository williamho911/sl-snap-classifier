from typing import List, Optional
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
        description: Optional[str] = None,
        filter_options: Optional[dict] = None,
        tenant_slug: str = "default",
    ) -> Dataset:
        """Create a new dataset or return existing one by identifier."""
        # Try to find existing dataset
        existing = await self.find_by_identifier(identifier)
        if existing:
            # Update filter_options if provided (re-classification may use a different template)
            if filter_options is not None:
                existing.filter_options = filter_options
                await self.session.commit()
                await self.session.refresh(existing)
            return existing

        # Create new dataset
        dataset = Dataset(
            identifier=identifier,
            name=name or identifier,
            description=description,
            filter_options=filter_options,
            tenant_slug=tenant_slug,
        )

        self.session.add(dataset)
        await self.session.commit()
        await self.session.refresh(dataset)

        return dataset

    async def get_filter_options_for_datasets(self, dataset_names: list[str], tenant_slug: str = "default") -> dict:
        """Get merged filter_options from multiple datasets by name, scoped to tenant."""
        query = select(Dataset.filter_options).filter(
            func.lower(Dataset.name).in_([n.lower() for n in dataset_names]),
            Dataset.deleted_at.is_(None),
            Dataset.filter_options.isnot(None),
            Dataset.tenant_slug == tenant_slug,
        )
        result = await self.session.execute(query)
        rows = result.scalars().all()

        sentiments = set()
        categories = set()
        products = set()
        for opts in rows:
            if isinstance(opts, dict):
                sentiments.update(opts.get('sentiments', []))
                categories.update(opts.get('categories', []))
                products.update(opts.get('products', []))

        return {
            'sentiments': sorted(sentiments),
            'categories': sorted(categories),
            'products': sorted(products),
        }

    async def get_all_filter_options(self, tenant_slug: str = "default") -> dict:
        """Get merged filter_options from all active datasets, scoped to tenant."""
        query = select(Dataset.filter_options).filter(
            Dataset.deleted_at.is_(None),
            Dataset.filter_options.isnot(None),
            Dataset.tenant_slug == tenant_slug,
        )
        result = await self.session.execute(query)
        rows = result.scalars().all()

        sentiments = set()
        categories = set()
        products = set()
        for opts in rows:
            if isinstance(opts, dict):
                sentiments.update(opts.get('sentiments', []))
                categories.update(opts.get('categories', []))
                products.update(opts.get('products', []))

        return {
            'sentiments': sorted(sentiments),
            'categories': sorted(categories),
            'products': sorted(products),
        }

    async def get_all_for_tenant(self, tenant_slug: str = "default", limit: int = 1000) -> List[Dataset]:
        """Get all active datasets for a specific tenant."""
        query = select(Dataset).filter(
            Dataset.deleted_at.is_(None),
            Dataset.tenant_slug == tenant_slug,
        ).limit(limit)
        result = await self.session.execute(query)
        return list(result.scalars().all())