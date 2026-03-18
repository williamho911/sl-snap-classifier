from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends, Header, Query

from app.repositories.dataset import DatasetRepository
from app.repositories.comment import CommentRepository
from app.schemas.responses.datasets import FilterOptions, ChartData, DatasetChartsResponse
from app.schemas.requests.datasets import DatasetChartsRequest
from core.factory.factory import Factory
from core.config import config

datasets_router = APIRouter()

# Default tenant slug for backward compatibility
DEFAULT_TENANT_SLUG = "cmrs"


@datasets_router.delete("/{dataset_identifier:path}")
async def delete_dataset(
    dataset_identifier: str,
    x_tenant_slug: Optional[str] = Header(None, alias="X-Tenant-Slug"),
    dataset_repository: DatasetRepository = Depends(Factory().get_dataset_repository),
):
    """
    Hard-delete a dataset and its comments. Also removes documents from OpenSearch.
    """
    tenant_slug = x_tenant_slug or DEFAULT_TENANT_SLUG

    dataset_info, comments_deleted = await dataset_repository.hard_delete_by_identifier(dataset_identifier)
    if not dataset_info:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_identifier}' not found")

    # Always attempt OpenSearch cleanup, silently ignore connection errors
    os_deleted = 0
    try:
        from core.services.opensearch_service import get_opensearch_service
        os_service = get_opensearch_service()
        result = os_service.delete_by_dataset_id(tenant_slug, dataset_info["id"])
        os_deleted = result.get("deleted", 0)
        print(f"🗑️ [DELETE] Removed {os_deleted} docs from OpenSearch for dataset '{dataset_identifier}'")
    except Exception as e:
        print(f"⚠️ [DELETE] OpenSearch cleanup failed (non-blocking): {e}")

    return {
        "deleted": True,
        "dataset_name": dataset_info["name"],
        "comments_deleted": comments_deleted,
        "opensearch_deleted": os_deleted,
    }


@datasets_router.get("/check-name")
async def check_dataset_name(
    name: str = Query(..., description="Dataset name to check for uniqueness"),
    dataset_repository: DatasetRepository = Depends(Factory().get_dataset_repository),
):
    """Check if a dataset name already exists."""
    existing = await dataset_repository.find_by_name(name)
    return {"exists": existing is not None, "name": name}


@datasets_router.get("/filters", response_model=FilterOptions)
async def get_filter_options(
    datasets: Optional[List[str]] = Query(None, description="Filter by dataset names for scoped options"),
    x_tenant_slug: Optional[str] = Header(None, alias="X-Tenant-Slug"),
    dataset_repository: DatasetRepository = Depends(Factory().get_dataset_repository),
    comment_repository: CommentRepository = Depends(Factory().get_comment_repository)
):
    """
    Get available filter options across all datasets.

    When OpenSearch is enabled, returns filter options using aggregations.
    The 'datasets' query parameter enables dynamic filtering - selecting datasets
    will scope the available categories, products, etc. to those datasets.

    Returns unique values for sentiments, categories, products, brands, and all datasets.
    Matches POC implementation from cmrs-poc/fastapi-server.py

    Args:
        datasets: Optional list of dataset names to scope filter options
        x_tenant_slug: Tenant identifier from header (defaults to 'default')

    Returns:
        FilterOptions: Object containing all available filter values

    Raises:
        500: If database error occurs
    """
    tenant_slug = x_tenant_slug or DEFAULT_TENANT_SLUG

    try:
        # Get sentiments/categories/products from classifier template config stored on datasets
        if datasets:
            template_options = await dataset_repository.get_filter_options_for_datasets(datasets)
        else:
            template_options = await dataset_repository.get_all_filter_options()

        # Get brands and dataset list from data (not part of template config)
        brands = []
        dataset_names = []

        if config.OPENSEARCH_ENABLED:
            try:
                from core.services.opensearch_service import get_opensearch_service
                os_service = get_opensearch_service()

                if not os_service.index_exists(tenant_slug):
                    print(f"📦 [FILTERS] Creating OpenSearch index for new tenant '{tenant_slug}'")
                    os_service.create_index(tenant_slug)

                print(f"🔍 [FILTERS] Using OpenSearch for tenant '{tenant_slug}', datasets={datasets}")
                filter_data = os_service.get_filter_options(tenant_slug, datasets=datasets)
                brands = filter_data.get('brands', [])
                dataset_names = filter_data.get('datasets', [])
            except Exception as os_error:
                print(f"⚠️ [FILTERS] OpenSearch error: {os_error}, falling back to PostgreSQL")

        # Fallback to PostgreSQL for brands/datasets if OpenSearch didn't provide them
        if not brands or not dataset_names:
            print(f"🔍 [FILTERS] Using PostgreSQL for brands/datasets")
            filter_data = await comment_repository.get_all_filter_options()
            brands = brands or filter_data.get('brands', [])
            if not dataset_names:
                all_datasets = await dataset_repository.get_all(skip=0, limit=1000)
                dataset_names = sorted([d.name for d in all_datasets if d.name])

        # Use template config for sentiments/categories/products, fall back to data if not available
        sentiments = template_options.get('sentiments', [])
        categories = template_options.get('categories', [])
        products = template_options.get('products', [])

        # If no template options stored yet (legacy datasets), fall back to data
        if not sentiments and not categories and not products:
            print(f"🔍 [FILTERS] No template config found, falling back to data query")
            data_options = await comment_repository.get_all_filter_options()
            sentiments = data_options.get('sentiments', [])
            categories = data_options.get('categories', [])
            products = data_options.get('products', [])

        return FilterOptions(
            sentiments=sentiments,
            categories=categories,
            products=products,
            brands=brands,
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
    x_tenant_slug: Optional[str] = Header(None, alias="X-Tenant-Slug"),
    comment_repository: CommentRepository = Depends(Factory().get_comment_repository)
):
    """
    Generate chart data for dataset visualization.

    When OpenSearch is enabled, uses aggregations for fast chart generation.
    Falls back to PostgreSQL for backward compatibility.

    Returns sentiment distribution, top categories, and top products charts
    with optional filtering. Matches POC implementation from cmrs-poc/fastapi-server.py

    Args:
        request: DatasetChartsRequest with optional filters
        x_tenant_slug: Tenant identifier from header (defaults to 'default')

    Returns:
        DatasetChartsResponse: Object containing chart data for sentiments, categories, and products

    Raises:
        500: If database error occurs
    """
    tenant_slug = x_tenant_slug or DEFAULT_TENANT_SLUG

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

        chart_data = None

        # Try OpenSearch first if enabled
        if config.OPENSEARCH_ENABLED:
            try:
                from core.services.opensearch_service import get_opensearch_service
                os_service = get_opensearch_service()

                # Check if index exists, create if not (lazy initialization for new tenants)
                if not os_service.index_exists(tenant_slug):
                    print(f"📦 [CHARTS] Creating OpenSearch index for new tenant '{tenant_slug}'")
                    os_service.create_index(tenant_slug)

                print(f"📊 [CHARTS] Using OpenSearch for tenant '{tenant_slug}'")
                chart_data = os_service.get_chart_data(tenant_slug, filters_dict)
            except Exception as os_error:
                print(f"⚠️ [CHARTS] OpenSearch error: {os_error}, falling back to PostgreSQL")

        # Fallback to PostgreSQL if OpenSearch didn't work (only when OpenSearch is disabled)
        if chart_data is None:
            print(f"📊 [CHARTS] Using PostgreSQL for chart generation")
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


@datasets_router.get("/list")
async def list_datasets(
    search: Optional[str] = Query(None, description="Search datasets by name"),
    dataset_repository: DatasetRepository = Depends(Factory().get_dataset_repository),
):
    """List active datasets, optionally filtered by search term."""
    datasets = await dataset_repository.search_datasets(search=search, limit=100)
    return [
        {"id": str(d.id), "name": d.name, "identifier": d.identifier}
        for d in datasets
    ]
