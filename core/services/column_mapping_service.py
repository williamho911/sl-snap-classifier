"""
Column Mapping Service for Data Harmonization

This service handles:
1. Auto-detection of column mappings using fuzzy matching
2. Preview generation from uploaded files
3. Validation of column mappings
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import pandas as pd
import io
from rapidfuzz import fuzz

# Column alias dictionary for fuzzy matching
COLUMN_ALIASES: Dict[str, List[str]] = {
    "uid": [
        "uid", "UID", "unique_id", "UniqueID", "Unique ID", "unique id",
        "record_uid", "Record UID", "uuid", "UUID", "id", "ID",
        "row_id", "Row ID", "entry_id", "Entry ID", "record id", "Record ID"
    ],
    "original_post_title": [
        "original_post_title", "post_title", "Post Title", "post title",
        "title", "Title", "article_title", "Article Title", "article title",
        "headline", "Headline", "subject", "Subject", "post_name", "Post Name",
        "post name", "original title", "Original Title", "Original Post Title"
    ],
    "comment_message": [
        "comment_message", "message", "Message", "comment", "Comment",
        "text", "Text", "body", "Body", "content", "Content",
        "message_body", "Message Body", "message body", "comment_text",
        "Comment Text", "comment text", "post_content", "Post Content",
        "post content", "description", "Description", "post body", "Post Body",
        "comment body", "Comment Body", "main text", "Main Text",
        "snippet", "Snippet", "SNIPPET"
    ],
    "commenter_name": [
        "commenter_name", "name", "Name", "author", "Author",
        "user", "User", "username", "Username", "user_name", "User Name",
        "user name", "poster", "Poster", "commenter", "Commenter",
        "author_name", "Author Name", "author name", "poster name", "Poster Name",
        "display name", "Display Name", "display_name"
    ],
    "comment_date": [
        "comment_date", "date", "Date", "posted_date", "Posted Date",
        "posted date", "created_at", "Created At", "created at",
        "timestamp", "Timestamp", "post_date", "Post Date", "post date",
        "created_date", "Created Date", "created date", "datetime", "DateTime",
        "posted_on", "Posted On", "posted on", "publish date", "Publish Date",
        "publish_date", "time", "Time", "post time", "Post Time"
    ],
    "comment_id": [
        "comment_id", "CommentID", "Comment ID", "comment id",
        "record_id", "Record ID", "record id", "post_id", "Post ID",
        "post id", "entry_id", "Entry ID", "entry id", "item_id", "Item ID",
        "item id", "message id", "Message ID", "message_id"
    ],
    "country": [
        "country", "Country", "region", "Region", "location", "Location",
        "country_code", "Country Code", "country code", "geo", "Geo",
        "geography", "Geography", "nation", "Nation", "territory", "Territory"
    ],
    "brand_name": [
        "brand_name", "brand", "Brand", "company", "Company",
        "brand_id", "Brand ID", "brand id", "organization", "Organization",
        "org", "Org", "company name", "Company Name", "company_name",
        "brand name", "Brand Name"
    ],
    "original_sentiment": [
        "original_sentiment", "sentiment", "Sentiment", "tone", "Tone",
        "mood", "Mood", "polarity", "Polarity", "feeling", "Feeling",
        "emotion", "Emotion", "original sentiment", "Original Sentiment"
    ]
}

# Required and optional fields
REQUIRED_FIELDS = ["uid", "original_post_title", "comment_message", "comment_date", "brand_name"]
OPTIONAL_FIELDS = ["commenter_name", "comment_id", "country", "original_sentiment"]

# Field descriptions for UI
FIELD_DESCRIPTIONS: Dict[str, str] = {
    "uid": "Unique identifier for each row/record",
    "original_post_title": "The title or headline of the post",
    "comment_message": "The main content or text of the comment/post",
    "commenter_name": "Name of the person who posted",
    "comment_date": "Date when the post/comment was created",
    "comment_id": "Numeric ID of the comment (auto-generated if not mapped)",
    "country": "Geographic location or country code",
    "brand_name": "Brand or company name being discussed",
    "original_sentiment": "Original sentiment classification if available"
}


@dataclass
class AutoMapping:
    """Represents an auto-detected column mapping"""
    source_column: Optional[str]
    confidence: float
    match_reason: str


@dataclass
class MappingValidation:
    """Validation result for column mappings"""
    is_valid: bool
    required_fields_mapped: List[str]
    missing_required: List[str]
    warnings: List[str]


class ColumnMappingService:
    """Service for handling column mapping operations"""

    def __init__(self):
        self.confidence_threshold = 70  # Minimum fuzzy match score (0-100)

    def auto_detect_mappings(self, source_columns: List[str]) -> Dict[str, AutoMapping]:
        """
        Auto-detect column mappings using fuzzy matching.

        Args:
            source_columns: List of column names from the uploaded file

        Returns:
            Dictionary mapping target fields to AutoMapping objects
        """
        mappings: Dict[str, AutoMapping] = {}
        used_columns: set = set()

        # Sort by required fields first to prioritize them
        all_fields = REQUIRED_FIELDS + OPTIONAL_FIELDS

        for target_field in all_fields:
            aliases = COLUMN_ALIASES.get(target_field, [])
            best_match: Optional[str] = None
            best_score: float = 0
            match_reason: str = "No match found"

            for source_col in source_columns:
                if source_col in used_columns:
                    continue

                # Check exact match first (case-insensitive)
                source_lower = source_col.lower().strip()
                if source_lower in [a.lower() for a in aliases]:
                    best_match = source_col
                    best_score = 100
                    match_reason = "Exact alias match"
                    break

                # Fuzzy match against aliases
                for alias in aliases:
                    # Use token_sort_ratio for better matching with word order variations
                    score = max(
                        fuzz.ratio(source_lower, alias.lower()),
                        fuzz.token_sort_ratio(source_lower, alias.lower()),
                        fuzz.partial_ratio(source_lower, alias.lower())
                    )

                    if score > best_score and score >= self.confidence_threshold:
                        best_score = score
                        best_match = source_col
                        match_reason = f"Fuzzy match: '{source_col}' → '{alias}' ({score}%)"

            if best_match:
                used_columns.add(best_match)

            mappings[target_field] = AutoMapping(
                source_column=best_match,
                confidence=best_score / 100,
                match_reason=match_reason
            )

        return mappings

    def validate_mapping(self, column_mapping: Dict[str, Optional[str]]) -> MappingValidation:
        """
        Validate that all required fields are mapped.

        Args:
            column_mapping: Dictionary mapping target fields to source columns

        Returns:
            MappingValidation object with validation results
        """
        required_mapped = []
        missing_required = []
        warnings = []

        # Check required fields
        for field in REQUIRED_FIELDS:
            if column_mapping.get(field):
                required_mapped.append(field)
            else:
                missing_required.append(field)

        # Check optional fields and generate warnings
        for field in OPTIONAL_FIELDS:
            if not column_mapping.get(field):
                if field == "comment_id":
                    warnings.append(f"{field} not mapped - will be auto-generated")
                elif field == "commenter_name":
                    warnings.append(f"{field} not mapped - will be set to 'Unknown'")
                else:
                    warnings.append(f"{field} not mapped - will be empty")

        return MappingValidation(
            is_valid=len(missing_required) == 0,
            required_fields_mapped=required_mapped,
            missing_required=missing_required,
            warnings=warnings
        )

    def read_file_preview(
        self,
        file_content: bytes,
        filename: str,
        preview_rows: int = 10
    ) -> Tuple[List[str], List[Dict[str, Any]], int]:
        """
        Read file and return preview data.

        Args:
            file_content: Raw file bytes
            filename: Name of the file (for determining format)
            preview_rows: Number of rows to preview

        Returns:
            Tuple of (columns, preview_data, total_rows)
        """
        # Determine file type
        file_ext = filename.lower().split('.')[-1]

        try:
            if file_ext in ['xlsx', 'xls']:
                df = pd.read_excel(io.BytesIO(file_content))
            elif file_ext == 'csv':
                df = pd.read_csv(io.BytesIO(file_content))
            else:
                raise ValueError(f"Unsupported file format: {file_ext}")

            # Get columns
            columns = df.columns.tolist()

            # Get total rows
            total_rows = len(df)

            # Get preview data
            preview_df = df.head(preview_rows)

            # Convert to list of dicts, handling NaN values
            preview_data = preview_df.fillna('').to_dict(orient='records')

            # Convert any non-string values to strings for JSON serialization
            for row in preview_data:
                for key, value in row.items():
                    if pd.isna(value):
                        row[key] = ''
                    elif not isinstance(value, str):
                        row[key] = str(value)

            return columns, preview_data, total_rows

        except Exception as e:
            raise ValueError(f"Error reading file: {str(e)}")

    def get_field_info(self) -> Dict[str, Dict[str, Any]]:
        """
        Get information about all fields for UI display.

        Returns:
            Dictionary with field information
        """
        return {
            "required_fields": [
                {
                    "name": field,
                    "description": FIELD_DESCRIPTIONS.get(field, ""),
                    "required": True
                }
                for field in REQUIRED_FIELDS
            ],
            "optional_fields": [
                {
                    "name": field,
                    "description": FIELD_DESCRIPTIONS.get(field, ""),
                    "required": False
                }
                for field in OPTIONAL_FIELDS
            ]
        }

    def apply_mapping_to_dataframe(
        self,
        df: pd.DataFrame,
        column_mapping: Dict[str, Optional[str]]
    ) -> pd.DataFrame:
        """
        Apply column mapping to a DataFrame, renaming columns to standard names.

        Args:
            df: Input DataFrame
            column_mapping: Mapping of target field names to source column names

        Returns:
            DataFrame with standardized column names
        """
        # Create reverse mapping (source -> target)
        rename_map = {}
        for target_field, source_col in column_mapping.items():
            if source_col and source_col in df.columns:
                rename_map[source_col] = target_field

        # Rename columns
        df_mapped = df.rename(columns=rename_map)

        # Ensure required columns exist
        for field in REQUIRED_FIELDS:
            if field not in df_mapped.columns:
                df_mapped[field] = ''

        # Handle optional columns
        for field in OPTIONAL_FIELDS:
            if field not in df_mapped.columns:
                if field == 'comment_id':
                    df_mapped[field] = range(1, len(df_mapped) + 1)
                elif field == 'commenter_name':
                    df_mapped[field] = 'Unknown'
                else:
                    df_mapped[field] = ''

        return df_mapped


# Singleton instance
column_mapping_service = ColumnMappingService()
