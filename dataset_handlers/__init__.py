"""
Merlina Dataset Module
Modular dataset loading, formatting, and validation for ORPO training
"""

from .base import DatasetLoader, DatasetFormatter, DatasetPipeline
from .loaders import HuggingFaceLoader, StreamingHuggingFaceLoader, InternalStoreLoader, MirroredHuggingFaceLoader, LocalFileLoader, UploadedDatasetLoader
from .internal_store import (
    InternalStore,
    InternalStoreConfig,
    InternalStoreError,
    Manifest,
    parse_swl_uri,
    is_private_name,
)
from .mirror import ensure_mirror, mirror_name, resolve_hf_revision
from .promote import promote, PromotePlan
from .formatters import (
    ChatMLFormatter,
    Llama3Formatter,
    MistralFormatter,
    Qwen3Formatter,
    CustomFormatter,
    RawFormatter,
    TokenizerFormatter,
    ChatTemplateError,
    formatter_options,
    get_formatter,
    get_chat_template_for_format,
    CHAT_TEMPLATES,
)
from .validators import validate_dataset_schema, DatasetValidationError
from .deduplication import (
    has_duplicates,
    count_duplicates,
    deduplicate_dataset,
    DedupeStrategy
)
from .factory import (
    create_loader,
    create_loader_from_config,
    create_pipeline_from_config,
    LoaderCreationError
)

__all__ = [
    'DatasetLoader',
    'DatasetFormatter',
    'DatasetPipeline',
    'HuggingFaceLoader',
    'StreamingHuggingFaceLoader',
    'InternalStoreLoader',
    'MirroredHuggingFaceLoader',
    'ensure_mirror',
    'mirror_name',
    'resolve_hf_revision',
    'InternalStore',
    'InternalStoreConfig',
    'InternalStoreError',
    'Manifest',
    'parse_swl_uri',
    'is_private_name',
    'promote',
    'PromotePlan',
    'LocalFileLoader',
    'UploadedDatasetLoader',
    'ChatMLFormatter',
    'Llama3Formatter',
    'MistralFormatter',
    'Qwen3Formatter',
    'CustomFormatter',
    'RawFormatter',
    'TokenizerFormatter',
    'ChatTemplateError',
    'formatter_options',
    'get_formatter',
    'get_chat_template_for_format',
    'CHAT_TEMPLATES',
    'validate_dataset_schema',
    'DatasetValidationError',
    'create_loader',
    'create_loader_from_config',
    'create_pipeline_from_config',
    'LoaderCreationError',
    'has_duplicates',
    'count_duplicates',
    'deduplicate_dataset',
    'DedupeStrategy',
]
