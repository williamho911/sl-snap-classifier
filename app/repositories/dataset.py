from typing import List, Optional, Tuple
from uuid import UUID
from sqlalchemy import select, func, delete as sa_delete
from sqlalchemy.ext.asyncio import AsyncSession

from core.repository import BaseRepository
from app.models.dataset import Dataset
from app.models.comment import Comment


class DatasetRepository(BaseRepository[Dataset]):
    """Repository for Dataset model."""

    async def hard_delete_by_identifier(self, identifier: str) -> Tuple[Optional[dict], int]:
        """
        Hard-delete a dataset by identifier or name. CASCADE deletes comments.

        Tries identifier first, then falls back to name lookup since the
        backend stores the user-facing name as datasetIdentifier while
        the classifier uses the S3 key as the actual identifier.

        Returns:
            Tuple of (dataset_info dict, comment_count) or (None, 0) if not found.
        """
        dataset = await self.find_by_identifier(identifier)
        if not dataset:
            return None, 0

        # Capture values before deletion (commit expires ORM attributes)
        dataset_info = {"id": str(dataset.id), "name": dataset.name}

        # Count comments before deletion
        comment_count_query = select(func.count()).where(Comment.dataset_id == dataset.id)
        result = await self.session.execute(comment_count_query)
        comment_count = result.scalar() or 0

        # Raw SQL DELETE so PostgreSQL CASCADE handles comments.
        # (ORM delete tries to SET NULL on comments.dataset_id which violates NOT NULL)
        await self.session.execute(sa_delete(Dataset).where(Dataset.id == dataset.id))
        await self.session.commit()

        return dataset_info, comment_count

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
        filter_options: Optional[dict] = None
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
            filter_options=filter_options
        )

        self.session.add(dataset)
        await self.session.commit()
        await self.session.refresh(dataset)

        return dataset

    async def get_filter_options_for_datasets(self, dataset_names: list[str]) -> dict:
        """Get merged filter_options from multiple datasets by name."""
        query = select(Dataset.filter_options).filter(
            func.lower(Dataset.name).in_([n.lower() for n in dataset_names]),
            Dataset.deleted_at.is_(None),
            Dataset.filter_options.isnot(None)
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

    async def get_all_filter_options(self) -> dict:
        """Get merged filter_options from all active datasets."""
        query = select(Dataset.filter_options).filter(
            Dataset.deleted_at.is_(None),
            Dataset.filter_options.isnot(None)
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

    async def search_datasets(self, search: Optional[str] = None, limit: int = 100) -> List[Dataset]:
        """Search datasets by name, returning active datasets ordered by creation date."""
        query = select(Dataset).filter(Dataset.deleted_at.is_(None))
        if search:
            query = query.filter(Dataset.name.ilike(f"%{search}%"))
        query = query.order_by(Dataset.created_at.desc()).limit(limit)
        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def get_max_row_number(self, dataset_id: UUID) -> int:
        """Get the maximum row_number for a dataset's comments."""
        query = select(func.coalesce(func.max(Comment.row_number), 0)).where(
            Comment.dataset_id == dataset_id
        )
        result = await self.session.execute(query)
        return result.scalar() or 0
