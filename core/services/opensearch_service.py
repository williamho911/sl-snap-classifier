"""
OpenSearch Service for CMRS

Handles all OpenSearch operations including:
- Index management (per-tenant indexes)
- Document indexing (single and bulk)
- Search and aggregations
- Filter options queries
- Chart data aggregations

Index naming convention: cmrs-{tenant-slug}-comments
Example: cmrs-acme-corp-comments

Architecture:
- One index per tenant containing all their datasets
- Dataset filtering via `dataset_name` field within the index
- PostgreSQL remains source of truth, OpenSearch as read-optimized replica
"""

import os
import json
import threading
from typing import Any, Dict, List, Optional
from datetime import datetime
from pathlib import Path

from opensearchpy import OpenSearch, helpers
from core.config import config


class OpenSearchService:
    """Service for interacting with OpenSearch."""

    # Path to mapping file
    MAPPING_FILE = Path(__file__).parent.parent.parent / "opensearch" / "mappings" / "comments_index.json"

    def __init__(self):
        """Initialize OpenSearch client."""
        self._client: Optional[OpenSearch] = None
        self._mapping: Optional[Dict] = None

    @property
    def client(self) -> OpenSearch:
        """Lazy initialization of OpenSearch client."""
        if self._client is None:
            auth = None
            if config.OPENSEARCH_USERNAME and config.OPENSEARCH_PASSWORD:
                auth = (config.OPENSEARCH_USERNAME, config.OPENSEARCH_PASSWORD)

            # Connection pool sized for single-thread use (thread-local instances)
            pool_kwargs = dict(
                timeout=30,
                max_retries=3,
                retry_on_timeout=True,
                pool_maxsize=3,
            )

            # Use OPENSEARCH_NODE (full URL) if provided, otherwise use HOST:PORT
            if config.OPENSEARCH_NODE:
                # Parse URL to determine if SSL is needed
                use_ssl = config.OPENSEARCH_NODE.startswith('https://')
                self._client = OpenSearch(
                    hosts=[config.OPENSEARCH_NODE],
                    http_auth=auth,
                    use_ssl=use_ssl,
                    verify_certs=config.OPENSEARCH_VERIFY_CERTS,
                    ssl_show_warn=False,
                    **pool_kwargs,
                )
            else:
                self._client = OpenSearch(
                    hosts=[{
                        'host': config.OPENSEARCH_HOST,
                        'port': config.OPENSEARCH_PORT
                    }],
                    http_auth=auth,
                    use_ssl=config.OPENSEARCH_USE_SSL,
                    verify_certs=config.OPENSEARCH_VERIFY_CERTS,
                    ssl_show_warn=False,
                    **pool_kwargs,
                )
        return self._client

    @property
    def mapping(self) -> Dict:
        """Load mapping from JSON file."""
        if self._mapping is None:
            if self.MAPPING_FILE.exists():
                with open(self.MAPPING_FILE, 'r') as f:
                    self._mapping = json.load(f)
            else:
                raise FileNotFoundError(f"Mapping file not found: {self.MAPPING_FILE}")
        return self._mapping

    def get_index_name(self, tenant_slug: str) -> str:
        """
        Get index name for a tenant.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp', 'hsbc-sg')

        Returns:
            Index name in format: cmrs-{tenant-slug}-comments
        """
        # Normalize tenant_slug: lowercase and replace underscores with hyphens
        normalized_slug = tenant_slug.lower().replace('_', '-')
        return f"{config.OPENSEARCH_INDEX_PREFIX}-{normalized_slug}-comments"

    @property
    def index_prefix(self) -> str:
        """Get the index prefix from config."""
        return config.OPENSEARCH_INDEX_PREFIX

    def health_check(self) -> Dict[str, Any]:
        """Check OpenSearch cluster health."""
        try:
            return self.client.cluster.health()
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def create_index(self, tenant_slug: str) -> bool:
        """
        Create an index for a tenant with the predefined mapping.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')

        Returns:
            True if created, False if already exists
        """
        index_name = self.get_index_name(tenant_slug)

        try:
            if not self.client.indices.exists(index=index_name):
                self.client.indices.create(index=index_name, body=self.mapping)
                print(f"Created index: {index_name}")
                return True
            else:
                print(f"Index already exists: {index_name}")
                return False
        except Exception as e:
            print(f"Error creating index {index_name}: {e}")
            raise

    def delete_index(self, tenant_slug: str) -> bool:
        """
        Delete an index for a tenant.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')

        Returns:
            True if deleted, False if didn't exist
        """
        index_name = self.get_index_name(tenant_slug)

        try:
            if self.client.indices.exists(index=index_name):
                self.client.indices.delete(index=index_name)
                print(f"Deleted index: {index_name}")
                return True
            return False
        except Exception as e:
            print(f"Error deleting index {index_name}: {e}")
            raise

    def list_tenant_indexes(self) -> List[str]:
        """
        List all tenant indexes.

        Returns:
            List of index names matching the prefix pattern
        """
        try:
            pattern = f"{config.OPENSEARCH_INDEX_PREFIX}-*-comments"
            indexes = self.client.indices.get(index=pattern)
            return list(indexes.keys())
        except Exception as e:
            if "index_not_found" in str(e).lower():
                return []
            raise

    def index_document(self, tenant_slug: str, doc: Dict[str, Any]) -> Dict:
        """
        Index a single document.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')
            doc: Document to index

        Returns:
            OpenSearch response
        """
        index_name = self.get_index_name(tenant_slug)

        try:
            response = self.client.index(
                index=index_name,
                id=doc.get('id'),
                body=doc,
                refresh=False
            )
            return response
        except Exception as e:
            print(f"Error indexing document: {e}")
            raise

    def bulk_index(self, tenant_slug: str, documents: List[Dict[str, Any]],
                   chunk_size: int = 1000) -> Dict[str, int]:
        """
        Bulk index documents for a tenant.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')
            documents: List of documents to index
            chunk_size: Number of documents per bulk request

        Returns:
            Dict with success and error counts
        """
        index_name = self.get_index_name(tenant_slug)

        def generate_actions():
            for doc in documents:
                yield {
                    "_index": index_name,
                    "_id": doc.get('id'),
                    "_source": doc
                }

        try:
            success, errors = helpers.bulk(
                self.client,
                generate_actions(),
                chunk_size=chunk_size,
                raise_on_error=False,
                raise_on_exception=False
            )
            return {"success": success, "errors": len(errors) if errors else 0}
        except Exception as e:
            print(f"Error bulk indexing: {e}")
            raise

    def transform_comment_for_indexing(self, comment: Dict[str, Any],
                                       dataset_name: str = None,
                                       tenant_slug: str = None) -> Dict[str, Any]:
        """
        Transform a PostgreSQL comment record to OpenSearch document format.
        Denormalizes JSON fields for efficient filtering/aggregation.

        Args:
            comment: Comment record from PostgreSQL
            dataset_name: Dataset name (if not in comment dict)
            tenant_slug: Tenant slug for verification/debugging

        Returns:
            Transformed document ready for indexing
        """
        # Extract main sentiment
        main_sentiment = None
        sentiment_scores = None
        if comment.get('sentiment_classification'):
            sent_class = comment['sentiment_classification']
            if isinstance(sent_class, list) and len(sent_class) > 0:
                sent_class = sent_class[0]
            if isinstance(sent_class, dict):
                main_sentiment = sent_class.get('main_sentiment')
                sentiment_scores = sent_class.get('sentiment_scores')

        # Extract main category
        main_category = None
        if comment.get('category_classification'):
            cat_class = comment['category_classification']
            if isinstance(cat_class, list) and len(cat_class) > 0:
                main_category = cat_class[0].get('category_name')
            elif isinstance(cat_class, dict):
                main_category = cat_class.get('category_name')

        # Extract main product
        main_product = None
        if comment.get('product_classification'):
            prod_class = comment['product_classification']
            if isinstance(prod_class, list) and len(prod_class) > 0:
                main_product = prod_class[0].get('product_name')
            elif isinstance(prod_class, dict):
                main_product = prod_class.get('product_name')

        # Handle brand_name - keep as array for multi-value keyword field
        brand_name = None
        if comment.get('brand_name'):
            brand = comment['brand_name']
            if isinstance(brand, list):
                brand_name = brand  # Keep as array
            elif isinstance(brand, str):
                brand_name = [brand]  # Wrap single value in array

        # Format comment_date
        comment_date = comment.get('comment_date')
        if comment_date and isinstance(comment_date, datetime):
            comment_date = comment_date.isoformat()

        return {
            "id": str(comment.get('id', '')),
            "tenant_slug": tenant_slug or comment.get('tenant_slug', ''),
            "dataset_id": str(comment.get('dataset_id', '')),
            "dataset_name": dataset_name or comment.get('dataset_name', ''),
            "uid": str(comment.get('uid', '')),
            "comment_id": str(comment.get('comment_id', '')) if comment.get('comment_id') else None,

            "comment_message": comment.get('comment_message', ''),
            "original_post_title": comment.get('original_post_title', ''),
            "comment_date": comment_date,
            "commenter_name": comment.get('commenter_name'),
            "country": comment.get('country', ''),

            # Denormalized fields for filtering/aggregation
            "brand_name": brand_name,
            "main_sentiment": main_sentiment,
            "main_category": main_category,
            "main_product": main_product,
            "sentiment_scores": sentiment_scores,

            # Original classification data (stored but not indexed)
            "sentiment_classification": comment.get('sentiment_classification'),
            "category_classification": comment.get('category_classification'),
            "product_classification": comment.get('product_classification'),
            "chunk": comment.get('chunk'),

            "original_sentiment": comment.get('original_sentiment'),
            "row_number": comment.get('row_number'),
            "has_error": comment.get('has_error', False),

            "created_at": comment.get('created_at').isoformat() if isinstance(comment.get('created_at'), datetime) else comment.get('created_at'),
            "updated_at": comment.get('updated_at').isoformat() if isinstance(comment.get('updated_at'), datetime) else comment.get('updated_at')
        }

    def get_filter_options(self, tenant_slug: str,
                           datasets: List[str] = None) -> Dict[str, Any]:
        """
        Get unique filter options using aggregations.
        Much faster than PostgreSQL DISTINCT on large datasets.

        When datasets are specified, returns SECONDARY filter options (categories,
        products, brands, sentiments) scoped to those datasets. The datasets list
        itself is ALWAYS returned unfiltered since it's the primary filter.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')
            datasets: Optional list of dataset names to scope secondary filters

        Returns:
            Dict with lists of unique values for each filter field and date range
        """
        index_name = self.get_index_name(tenant_slug)

        # Build query filter - always exclude error records
        must_filters = [{"term": {"has_error": False}}]

        # Add dataset filter if specified (scopes SECONDARY filters only)
        if datasets:
            must_filters.append({"terms": {"dataset_name": datasets}})

        query = {"bool": {"must": must_filters}}

        body = {
            "size": 0,
            "query": query,
            "aggs": {
                # Secondary filters - scoped by dataset selection
                "sentiments": {
                    "terms": {"field": "main_sentiment", "size": 100}
                },
                "categories": {
                    "terms": {"field": "main_category", "size": 100}
                },
                "products": {
                    "terms": {"field": "main_product", "size": 100}
                },
                "brands": {
                    "terms": {"field": "brand_name", "size": 100}
                },
                "countries": {
                    "terms": {"field": "country", "size": 50}
                },
                "date_range": {
                    "stats": {"field": "comment_date"}
                },
                # PRIMARY filter - datasets always unfiltered (uses global aggregation)
                # Global aggregation ignores the query filter, showing ALL datasets
                "all_datasets": {
                    "global": {},
                    "aggs": {
                        "datasets": {
                            "filter": {"term": {"has_error": False}},
                            "aggs": {
                                "names": {
                                    "terms": {"field": "dataset_name", "size": 1000}
                                }
                            }
                        }
                    }
                }
            }
        }

        try:
            response = self.client.search(index=index_name, body=body)
            aggs = response.get('aggregations', {})

            # Process date range stats
            date_stats = aggs.get('date_range', {})
            date_range = None
            if date_stats.get('min') and date_stats.get('max'):
                date_range = {
                    "min": date_stats.get('min_as_string'),
                    "max": date_stats.get('max_as_string')
                }

            # Extract datasets from global aggregation (always unfiltered)
            all_datasets_agg = aggs.get('all_datasets', {}).get('datasets', {}).get('names', {})
            all_datasets = [b['key'] for b in all_datasets_agg.get('buckets', [])]

            return {
                "sentiments": [b['key'] for b in aggs.get('sentiments', {}).get('buckets', [])],
                "categories": [b['key'] for b in aggs.get('categories', {}).get('buckets', [])],
                "products": [b['key'] for b in aggs.get('products', {}).get('buckets', [])],
                "brands": [b['key'] for b in aggs.get('brands', {}).get('buckets', [])],
                "datasets": all_datasets,  # Primary filter - always ALL datasets
                "countries": [b['key'] for b in aggs.get('countries', {}).get('buckets', [])],
                "date_range": date_range
            }
        except Exception as e:
            print(f"Error getting filter options: {e}")
            raise

    def get_chart_data(self, tenant_slug: str, filters: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Get chart aggregation data with filters.
        Returns sentiment distribution, top categories, top products, and trends.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')
            filters: Optional filters dict with keys:
                - datasets, brands, sentiments, categories, products
                - start_date, end_date

        Returns:
            Dict with chart data for sentiment, category, product distributions and trends
        """
        index_name = self.get_index_name(tenant_slug)

        # Build filter query - always exclude error records
        must_filters = [{"term": {"has_error": False}}]

        if filters:
            if filters.get('datasets'):
                must_filters.append({"terms": {"dataset_name": filters['datasets']}})
            if filters.get('brands'):
                must_filters.append({"terms": {"brand_name": filters['brands']}})
            if filters.get('sentiments'):
                sentiments = [s.capitalize() for s in filters['sentiments']]
                must_filters.append({"terms": {"main_sentiment": sentiments}})
            if filters.get('categories'):
                must_filters.append({"terms": {"main_category": filters['categories']}})
            if filters.get('products'):
                must_filters.append({"terms": {"main_product": filters['products']}})
            if filters.get('countries'):
                must_filters.append({"terms": {"country": filters['countries']}})

            # Date range
            date_range = {}
            if filters.get('start_date'):
                date_range["gte"] = filters['start_date']
            if filters.get('end_date'):
                date_range["lte"] = filters['end_date']
            if date_range:
                must_filters.append({"range": {"comment_date": date_range}})

        query = {"match_all": {}}
        if must_filters:
            query = {"bool": {"filter": must_filters}}

        body = {
            "size": 0,
            "track_total_hits": True,  # Get accurate total count beyond 10,000
            "query": query,
            "aggs": {
                "sentiment_distribution": {
                    "terms": {"field": "main_sentiment", "size": 10}
                },
                "top_categories": {
                    "terms": {"field": "main_category", "size": 10}
                },
                "top_products": {
                    "terms": {"field": "main_product", "size": 10}
                },
                "trends_over_time": {
                    "date_histogram": {
                        "field": "comment_date",
                        "calendar_interval": "month",
                        "format": "yyyy-MM",
                        "min_doc_count": 0
                    }
                }
            }
        }

        try:
            response = self.client.search(index=index_name, body=body)
            aggs = response.get('aggregations', {})
            total = response.get('hits', {}).get('total', {}).get('value', 0)

            # Color palettes
            sentiment_colors = {
                'Positive': '#28a745',
                'Negative': '#dc3545',
                'Neutral': '#ffc107'
            }
            category_colors = ['#007bff', '#6610f2', '#6f42c1', '#e83e8c', '#fd7e14',
                              '#20c997', '#17a2b8', '#ffc107', '#dc3545', '#343a40']
            product_colors = ['#17a2b8', '#20c997', '#fd7e14', '#e83e8c', '#6f42c1',
                             '#6610f2', '#007bff', '#ffc107', '#dc3545', '#343a40']

            # Process sentiment data
            sentiment_buckets = aggs.get('sentiment_distribution', {}).get('buckets', [])
            sentiment_total = sum(b['doc_count'] for b in sentiment_buckets)
            sentiment_data = {
                'labels': [f"{b['key']} ({b['doc_count']/sentiment_total:.2%})" if sentiment_total > 0 else b['key']
                          for b in sentiment_buckets],
                'data': [b['doc_count'] for b in sentiment_buckets],
                'colors': [sentiment_colors.get(b['key'], '#6c757d') for b in sentiment_buckets],
                'total': sentiment_total
            }

            # Process category data
            category_buckets = aggs.get('top_categories', {}).get('buckets', [])
            category_total = sum(b['doc_count'] for b in category_buckets)
            category_data = {
                'labels': [f"{b['key']} ({b['doc_count']/category_total:.2%})" if category_total > 0 else b['key']
                          for b in category_buckets],
                'data': [b['doc_count'] for b in category_buckets],
                'colors': category_colors[:len(category_buckets)],
                'total': category_total
            }

            # Process product data
            product_buckets = aggs.get('top_products', {}).get('buckets', [])
            product_total = sum(b['doc_count'] for b in product_buckets)
            product_data = {
                'labels': [f"{b['key']} ({b['doc_count']/product_total:.2%})" if product_total > 0 else b['key']
                          for b in product_buckets],
                'data': [b['doc_count'] for b in product_buckets],
                'colors': product_colors[:len(product_buckets)],
                'total': product_total
            }

            # Process trends data
            trends_buckets = aggs.get('trends_over_time', {}).get('buckets', [])
            trends_data = {
                'labels': [b['key_as_string'] for b in trends_buckets],
                'data': [b['doc_count'] for b in trends_buckets]
            }

            return {
                'sentiment_data': sentiment_data,
                'category_data': category_data,
                'product_data': product_data,
                'trends_data': trends_data,
                'total_rows': total
            }
        except Exception as e:
            print(f"Error getting chart data: {e}")
            raise

    def search_comments(self, tenant_slug: str, query_text: str = None,
                        filters: Dict[str, Any] = None, size: int = 100,
                        from_: int = 0) -> Dict[str, Any]:
        """
        Search comments with full-text search and filters.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')
            query_text: Text to search in comment_message and original_post_title
            filters: Optional filters dict
            size: Number of results to return
            from_: Offset for pagination

        Returns:
            Dict with total count, hits, and query time
        """
        index_name = self.get_index_name(tenant_slug)

        must_clauses = []
        filter_clauses = [{"term": {"has_error": False}}]  # Always exclude error records

        # Full-text search
        if query_text:
            must_clauses.append({
                "multi_match": {
                    "query": query_text,
                    "fields": ["comment_message", "original_post_title"],
                    "type": "best_fields",
                    "fuzziness": "AUTO"
                }
            })

        # Filters
        if filters:
            if filters.get('datasets'):
                filter_clauses.append({"terms": {"dataset_name": filters['datasets']}})
            if filters.get('brands'):
                filter_clauses.append({"terms": {"brand_name": filters['brands']}})
            if filters.get('sentiments'):
                sentiments = [s.capitalize() for s in filters['sentiments']]
                filter_clauses.append({"terms": {"main_sentiment": sentiments}})
            if filters.get('categories'):
                filter_clauses.append({"terms": {"main_category": filters['categories']}})
            if filters.get('products'):
                filter_clauses.append({"terms": {"main_product": filters['products']}})
            if filters.get('countries'):
                filter_clauses.append({"terms": {"country": filters['countries']}})

        # Build query
        if must_clauses or filter_clauses:
            query = {"bool": {}}
            if must_clauses:
                query["bool"]["must"] = must_clauses
            if filter_clauses:
                query["bool"]["filter"] = filter_clauses
        else:
            query = {"match_all": {}}

        body = {
            "query": query,
            "size": size,
            "from": from_,
            "sort": [{"comment_date": {"order": "desc"}}],
            "highlight": {
                "fields": {
                    "comment_message": {},
                    "original_post_title": {}
                }
            }
        }

        try:
            response = self.client.search(index=index_name, body=body)
            hits = response.get('hits', {})

            return {
                'total': hits.get('total', {}).get('value', 0),
                'hits': [
                    {
                        **hit['_source'],
                        '_score': hit.get('_score'),
                        '_highlight': hit.get('highlight', {})
                    }
                    for hit in hits.get('hits', [])
                ],
                'took': response.get('took', 0)
            }
        except Exception as e:
            print(f"Error searching comments: {e}")
            raise

    def get_document_count(self, tenant_slug: str) -> int:
        """
        Get total document count for a tenant.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')

        Returns:
            Number of documents in the index
        """
        index_name = self.get_index_name(tenant_slug)
        try:
            response = self.client.count(index=index_name)
            return response.get('count', 0)
        except Exception as e:
            if "index_not_found" in str(e).lower():
                return 0
            print(f"Error getting document count: {e}")
            raise

    def refresh_index(self, tenant_slug: str) -> bool:
        """
        Manually refresh an index to make documents searchable immediately.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')

        Returns:
            True if successful
        """
        index_name = self.get_index_name(tenant_slug)
        try:
            self.client.indices.refresh(index=index_name)
            return True
        except Exception as e:
            print(f"Error refreshing index: {e}")
            raise

    def fetch_comments_for_ama(self, tenant_slug: str, filters: Dict[str, Any] = None,
                               max_rows: int = 50000) -> List[Dict[str, Any]]:
        """
        Fetch comments from OpenSearch for AMA processing.
        Uses scroll API for efficient retrieval of large result sets.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')
            filters: Optional filters dict with keys:
                - datasets, brands, sentiments, categories, products
                - start_date, end_date
            max_rows: Maximum number of rows to return (default 50000)

        Returns:
            List of comment dictionaries in format expected by AI processing
        """
        index_name = self.get_index_name(tenant_slug)

        # Build filter query - always exclude error records
        must_filters = [{"term": {"has_error": False}}]

        if filters:
            if filters.get('datasets'):
                must_filters.append({"terms": {"dataset_name": filters['datasets']}})
            if filters.get('brands'):
                must_filters.append({"terms": {"brand_name": filters['brands']}})
            if filters.get('sentiments'):
                sentiments = [s.capitalize() for s in filters['sentiments']]
                must_filters.append({"terms": {"main_sentiment": sentiments}})
            if filters.get('categories'):
                must_filters.append({"terms": {"main_category": filters['categories']}})
            if filters.get('products'):
                must_filters.append({"terms": {"main_product": filters['products']}})
            if filters.get('countries'):
                must_filters.append({"terms": {"country": filters['countries']}})

            # Date range
            date_range = {}
            if filters.get('start_date'):
                date_range["gte"] = filters['start_date']
            if filters.get('end_date'):
                date_range["lte"] = filters['end_date']
            if date_range:
                must_filters.append({"range": {"comment_date": date_range}})

        query = {"bool": {"must": must_filters}}

        # Fields to return - matching format expected by AI processing
        source_fields = [
            "uid", "comment_message", "main_sentiment", "main_category",
            "main_product", "brand_name", "comment_date", "country",
            "original_post_title", "commenter_name", "comment_id",
            "sentiment_classification", "category_classification",
            "product_classification", "chunk", "dataset_id"
        ]

        try:
            results = []
            batch_size = 10000  # Optimal batch size for scroll

            # Initial search request with scroll
            response = self.client.search(
                index=index_name,
                body={
                    "query": query,
                    "size": batch_size,
                    "sort": [{"comment_date": {"order": "desc"}}],
                    "_source": source_fields
                },
                scroll="2m"
            )

            scroll_id = response.get("_scroll_id")
            hits = response.get("hits", {}).get("hits", [])

            # Process initial batch
            for hit in hits:
                if len(results) >= max_rows:
                    break
                results.append(hit["_source"])

            # Continue scrolling until no more results or max_rows reached
            while hits and len(results) < max_rows:
                response = self.client.scroll(
                    scroll_id=scroll_id,
                    scroll="2m"
                )
                scroll_id = response.get("_scroll_id")
                hits = response.get("hits", {}).get("hits", [])

                for hit in hits:
                    if len(results) >= max_rows:
                        break
                    results.append(hit["_source"])

            # Clear scroll context to free resources
            try:
                self.client.clear_scroll(scroll_id=scroll_id)
            except Exception:
                pass  # Ignore errors on cleanup

            print(f"✅ [OPENSEARCH] Fetched {len(results)} comments for AMA processing")
            return results[:max_rows]

        except Exception as e:
            print(f"Error fetching comments from OpenSearch: {e}")
            raise

    def delete_by_dataset_id(self, tenant_slug: str, dataset_id: str) -> Dict[str, Any]:
        """
        Delete all documents for a dataset from OpenSearch.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')
            dataset_id: The dataset UUID to delete documents for

        Returns:
            Dict with deleted count and any failures
        """
        index_name = self.get_index_name(tenant_slug)

        query_body = {"query": {"term": {"dataset_id": dataset_id}}}

        # Count first
        count_resp = self.client.count(index=index_name, body=query_body)
        total = count_resp.get("count", 0)

        if total == 0:
            return {"deleted": 0, "failures": []}

        result = self.client.delete_by_query(
            index=index_name,
            body=query_body,
            refresh=True,
        )

        return {
            "deleted": result.get("deleted", 0),
            "failures": result.get("failures", []),
        }

    def index_exists(self, tenant_slug: str) -> bool:
        """
        Check if an index exists for a tenant.

        Args:
            tenant_slug: Tenant slug (e.g., 'acme-corp')

        Returns:
            True if index exists, False otherwise
        """
        index_name = self.get_index_name(tenant_slug)
        try:
            return self.client.indices.exists(index=index_name)
        except Exception as e:
            print(f"Error checking index existence: {e}")
            return False


# Thread-local storage — each Celery worker thread gets its own OpenSearch
# client with isolated SSL connections, preventing SIGSEGV from concurrent
# OpenSSL operations on shared connection state.
_thread_local = threading.local()


def get_opensearch_service() -> OpenSearchService:
    """Get or create a thread-local OpenSearch service instance."""
    if not hasattr(_thread_local, 'opensearch_service') or _thread_local.opensearch_service is None:
        _thread_local.opensearch_service = OpenSearchService()
    return _thread_local.opensearch_service
