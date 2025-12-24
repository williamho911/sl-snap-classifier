from fastapi import APIRouter, HTTPException, Depends

from app.repositories.dataset import DatasetRepository
from app.repositories.comment import CommentRepository
from app.schemas.responses.datasets import FilterOptions, ChartData, DatasetChartsResponse
from app.schemas.requests.datasets import DatasetChartsRequest
from core.factory.factory import Factory

datasets_router = APIRouter()


@datasets_router.get("/filters", response_model=FilterOptions)
async def get_filter_options(
    dataset_repository: DatasetRepository = Depends(Factory().get_dataset_repository),
    comment_repository: CommentRepository = Depends(Factory().get_comment_repository)
):
    """
    Get available filter options across all datasets.

    Returns unique values for sentiments, categories, products, brands, and all datasets.
    Matches POC implementation from cmrs-poc/fastapi-server.py

    Returns:
        FilterOptions: Object containing all available filter values

    Raises:
        500: If database error occurs
    """
    try:
        # Get filter options from all comments
        filter_data = await comment_repository.get_all_filter_options()

        # Get all available datasets (matching POC behavior)
        all_datasets = await dataset_repository.get_all(skip=0, limit=1000)
        dataset_names = sorted([d.name for d in all_datasets if d.name])

        # Build response (sentiments hardcoded like POC)
        return FilterOptions(
            sentiments=['positive', 'neutral', 'negative'],
            categories=filter_data.get('categories', []),
            products=filter_data.get('products', []),
            brands=filter_data.get('brands', []),
            datasets=dataset_names
        )

    except Exception as e:
        print(f"Error getting filter options: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving filter options: {str(e)}"
        )


@datasets_router.post("/charts", response_model=DatasetChartsResponse)
async def get_dataset_charts(
    request: DatasetChartsRequest,
    comment_repository: CommentRepository = Depends(Factory().get_comment_repository)
):
    """
    Generate chart data for dataset visualization.

    Returns sentiment distribution, top categories, and top products charts
    with optional filtering. Matches POC implementation from cmrs-poc/fastapi-server.py

    Args:
        request: DatasetChartsRequest with optional filters

    Returns:
        DatasetChartsResponse: Object containing chart data for sentiments, categories, and products

    Raises:
        500: If database error occurs
    """
    try:
        filters = request.filters if request.filters else None

        # Apply filtering if filters are provided
        if filters:
            comments = await comment_repository.filter_comments(
                sentiments=filters.sentiments,
                categories=filters.categories,
                products=filters.products,
                brands=filters.brands,
                datasets=filters.datasets,
                start_date=filters.startDate,
                end_date=filters.endDate
            )
        else:
            # Get all comments if no filters
            from sqlalchemy import select
            from app.models.comment import Comment
            query = select(Comment)
            result = await comment_repository.session.execute(query)
            comments = result.scalars().all()

        total_rows = len(comments)

        if not comments:
            # Return empty chart data if no comments found
            empty_chart = ChartData(labels=[], data=[], colors=[], total=0)
            return DatasetChartsResponse(
                success=True,
                sentiment_distribution=empty_chart,
                top_categories=empty_chart,
                top_products=empty_chart,
                total_rows=0
            )

        # Generate chart data
        sentiment_data = await comment_repository.generate_sentiment_chart_data(comments)
        category_data = await comment_repository.generate_category_chart_data(comments, top_n=10)
        product_data = await comment_repository.generate_product_chart_data(comments, top_n=10)

        # Convert dict to ChartData objects
        sentiment_chart = ChartData(
            labels=sentiment_data['labels'],
            data=sentiment_data['data'],
            colors=sentiment_data['colors'],
            total=sentiment_data['total']
        )

        category_chart = ChartData(
            labels=category_data['labels'],
            data=category_data['data'],
            colors=category_data['colors'],
            total=category_data['total']
        )

        product_chart = ChartData(
            labels=product_data['labels'],
            data=product_data['data'],
            colors=product_data['colors'],
            total=product_data['total']
        )

        return DatasetChartsResponse(
            success=True,
            sentiment_distribution=sentiment_chart,
            top_categories=category_chart,
            top_products=product_chart,
            total_rows=total_rows
        )

    except Exception as e:
        print(f"Error generating dataset charts: {e}")
        import traceback
        traceback.print_exc()

        # Return error response
        empty_chart = ChartData(labels=[], data=[], colors=[], total=0)
        return DatasetChartsResponse(
            success=False,
            sentiment_distribution=empty_chart,
            top_categories=empty_chart,
            top_products=empty_chart,
            total_rows=0,
            error=str(e)
        )
