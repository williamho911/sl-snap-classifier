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
        # Build filters dict for optimized query
        filters_dict = None
        if request.filters:
            filters_dict = {
                'sentiments': request.filters.sentiments,
                'categories': request.filters.categories,
                'products': request.filters.products,
                'brands': request.filters.brands,
                'datasets': request.filters.datasets,
                'start_date': request.filters.startDate,
                'end_date': request.filters.endDate
            }

        # Use optimized SQL-based chart generation (no memory loading)
        chart_data = await comment_repository.generate_charts_optimized(filters_dict)

        # Convert to response format
        sentiment_chart = ChartData(
            labels=chart_data['sentiment_data']['labels'],
            data=chart_data['sentiment_data']['data'],
            colors=chart_data['sentiment_data']['colors'],
            total=chart_data['sentiment_data']['total']
        )

        category_chart = ChartData(
            labels=chart_data['category_data']['labels'],
            data=chart_data['category_data']['data'],
            colors=chart_data['category_data']['colors'],
            total=chart_data['category_data']['total']
        )

        product_chart = ChartData(
            labels=chart_data['product_data']['labels'],
            data=chart_data['product_data']['data'],
            colors=chart_data['product_data']['colors'],
            total=chart_data['product_data']['total']
        )

        return DatasetChartsResponse(
            success=True,
            sentiment_distribution=sentiment_chart,
            top_categories=category_chart,
            top_products=product_chart,
            total_rows=chart_data['total_rows']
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
