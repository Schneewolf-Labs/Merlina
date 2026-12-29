"""
Constants and configuration values for Merlina training system.

This module centralizes shared validation thresholds and helper lookups
used by pre-flight validation.
"""

from typing import Dict, List


# =============================================================================
# Disk Space Estimates (in GB)
# =============================================================================

# Estimated disk space requirements for model checkpoints and outputs
DISK_SPACE_ESTIMATES: Dict[str, int] = {
    "3b": 10,
    "7b": 20,
    "8b": 20,
    "13b": 30,
    "14b": 30,
    "34b": 70,
    "70b": 140,
}

# Default disk space estimate when model size cannot be determined
DEFAULT_DISK_SPACE_ESTIMATE = 25


# =============================================================================
# Gated Models (require HuggingFace token)
# =============================================================================

# List of model prefixes that are gated and require authentication
GATED_MODEL_PREFIXES: List[str] = [
    "meta-llama/Llama-2",
    "meta-llama/Meta-Llama-3",
    "meta-llama/Llama-3",
    "mistralai/Mixtral",
    "mistralai/Mistral",
    "google/gemma",
]


# =============================================================================
# Training Parameter Validation Thresholds
# =============================================================================

# LoRA rank warnings
MAX_RECOMMENDED_LORA_RANK = 256

# Effective batch size warnings
MIN_EFFECTIVE_BATCH_SIZE = 4
MAX_EFFECTIVE_BATCH_SIZE = 128

# Learning rate warnings
MAX_RECOMMENDED_LEARNING_RATE = 1e-4


# =============================================================================
# GPU / CUDA Configuration
# =============================================================================

# Minimum compute capability for Flash Attention 2
FLASH_ATTENTION_MIN_COMPUTE_CAP = 8


# =============================================================================
# Helper Functions
# =============================================================================

def get_disk_space_estimate(model_name: str) -> int:
    """
    Get estimated disk space requirement for model checkpoints.

    Args:
        model_name: Model name or path (case-insensitive matching)

    Returns:
        Estimated disk space in GB
    """
    model_lower = model_name.lower()

    for size_key, space in DISK_SPACE_ESTIMATES.items():
        if size_key in model_lower:
            return space

    return DEFAULT_DISK_SPACE_ESTIMATE


def is_gated_model(model_name: str) -> bool:
    """
    Check if a model is gated and requires authentication.

    Args:
        model_name: Model name or HuggingFace repo ID

    Returns:
        True if the model is gated
    """
    return any(prefix in model_name for prefix in GATED_MODEL_PREFIXES)
