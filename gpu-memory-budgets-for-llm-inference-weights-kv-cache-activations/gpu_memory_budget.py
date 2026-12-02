"""GPU memory budget helpers: increment 1 (weights and basic helpers).

This module will grow across increments; currently it provides constants,
validators, and helpers for model weight memory. Later increments will add
KV cache and overall serving-budget utilities.
"""

from __future__ import annotations

GIB: int = 1024 ** 3


def integer(name: str, value: int, minimum: int = 1) -> int:
    """Validate an integer argument.

    Ensures ``value`` is an ``int`` (but not ``bool``) and ``>= minimum``.
    Returns the value unchanged on success.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def number(name: str, value: float | int, minimum: float = 0.0) -> float:
    """Validate a numeric (int or float) argument.

    Ensures ``value`` is a real number (``int`` or ``float`` but not ``bool``)
    and ``>= minimum``. Returns the value coerced to ``float`` on success.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return float(value)


def weight_memory_bytes(parameter_count: int, bytes_per_parameter: float) -> int:
    """Return model weight memory in bytes.

    ``parameter_count`` is the number of parameters; ``bytes_per_parameter``
    is the effective storage cost per parameter (e.g. 2 for fp16, 1 for int8).

    The result is rounded to the nearest integer byte via ``round``.
    """

    params = integer("parameter_count", parameter_count, minimum=1)
    bpp = number("bytes_per_parameter", bytes_per_parameter, minimum=0.0)
    # Use standard rounding but ensure at least 1 byte when there are
    # parameters and a positive effective bytes/parameter.
    total = round(params * bpp)
    if total <= 0 and params > 0 and bpp > 0.0:
        total = 1
    return int(total)


def bytes_to_gib(bytes_value: int) -> float:
    """Convert a byte count to GiB.

    Uses binary gigabytes (1 GiB = 1024**3 bytes).
    """

    integer("bytes_value", bytes_value, minimum=0)
    return bytes_value / float(GIB)


# Increment 2: KV cache memory helpers for different attention layouts.


def kv_cache_bytes_per_token(
    hidden_size: int,
    num_kv_heads: int,
    bytes_per_value: float,
) -> int:
    """Return KV cache bytes per token for multi-query/grouped attention.

    ``hidden_size`` is the model's embedding dimension. ``num_kv_heads`` is
    the number of distinct K/V heads (1 for MQA, < num_attention_heads for
    GQA, or == num_attention_heads for full MHA). ``bytes_per_value`` is the
    storage cost per value element (e.g. 2 for fp16).

    This helper assumes keys and values are both stored and that the per-head
    dimension is ``hidden_size / num_kv_heads``.
    """

    h = integer("hidden_size", hidden_size, minimum=1)
    kv_heads = integer("num_kv_heads", num_kv_heads, minimum=1)
    bpv = number("bytes_per_value", bytes_per_value, minimum=0.0)

    if h % kv_heads != 0:
        raise ValueError("hidden_size must be divisible by num_kv_heads")

    head_dim = h // kv_heads
    # Two tensors (K and V), each of shape [num_kv_heads, head_dim].
    total_elements = 2 * kv_heads * head_dim
    total_bytes = round(total_elements * bpv)
    return int(total_bytes)


def kv_cache_bytes(
    hidden_size: int,
    num_kv_heads: int,
    bytes_per_value: float,
    max_tokens: int,
) -> int:
    """Return total KV cache bytes for a given maximum token count.

    Derived from ``kv_cache_bytes_per_token`` multiplied by ``max_tokens``.
    """

    per_token = kv_cache_bytes_per_token(hidden_size, num_kv_heads, bytes_per_value)
    tokens = integer("max_tokens", max_tokens, minimum=1)
    total_bytes = round(per_token * tokens)
    return int(total_bytes)


# Increment 3: overall serving-memory budget.


def serving_peak_bytes(
    parameter_count: int,
    bytes_per_parameter: float,
    hidden_size: int,
    num_kv_heads: int,
    bytes_per_value: float,
    max_tokens: int,
    transient_fraction: float,
    persistent_overhead_bytes: int,
) -> int:
    """Estimate peak serving memory usage in bytes.

    The estimate is a simple deterministic sum of:
    - model weights
    - KV cache (for ``max_tokens``)
    - a transient allowance as a fraction of (weights + KV)
    - fixed persistent overhead (e.g. runtime, allocator buffers).
    """

    weights = weight_memory_bytes(parameter_count, bytes_per_parameter)
    kv = kv_cache_bytes(hidden_size, num_kv_heads, bytes_per_value, max_tokens)
    tf = number("transient_fraction", transient_fraction, minimum=0.0)
    overhead = integer("persistent_overhead_bytes", persistent_overhead_bytes, minimum=0)

    base = weights + kv
    transient = round(base * tf)
    total = base + transient + overhead
    return int(total)
