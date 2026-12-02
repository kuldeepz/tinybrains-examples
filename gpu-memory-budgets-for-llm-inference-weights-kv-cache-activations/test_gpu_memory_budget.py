"""Tests for increment 1 of gpu_memory_budget helpers.

Covers validators and weight-memory computation.
"""

from __future__ import annotations

import math
import pytest

import gpu_memory_budget as gmb


def test_gib_constant():
    assert gmb.GIB == 1024**3


@pytest.mark.parametrize(
    "value",
    [1, 10, 123456],
)
def test_integer_valid(value: int) -> None:
    assert gmb.integer("x", value) == value


@pytest.mark.parametrize("value", [0, -1])
def test_integer_minimum_enforced(value: int) -> None:
    with pytest.raises(ValueError):
        gmb.integer("x", value)


@pytest.mark.parametrize("value", [True, False, 1.0, "1"])
def test_integer_type_checks(value) -> None:
    with pytest.raises(ValueError):
        gmb.integer("x", value)


@pytest.mark.parametrize("value", [0.0, 1.5, 10, 3.14159])
def test_number_valid(value) -> None:
    result = gmb.number("x", value)
    assert isinstance(result, float)
    assert math.isclose(result, float(value))


@pytest.mark.parametrize("value", [-0.1, -1])
def test_number_minimum_enforced(value) -> None:
    with pytest.raises(ValueError):
        gmb.number("x", value)


@pytest.mark.parametrize("value", [True, False, "1"])
def test_number_type_checks(value) -> None:
    with pytest.raises(ValueError):
        gmb.number("x", value)


def test_weight_memory_bytes_simple() -> None:
    # 1B parameters at 2 bytes each = 2e9 bytes.
    assert gmb.weight_memory_bytes(1_000_000_000, 2.0) == 2_000_000_000


def test_weight_memory_bytes_rounding() -> None:
    # Fractional BPP is multiplied; Python's round yields nearest even.
    # 3 * 1.5 = 4.5 -> 4.
    assert gmb.weight_memory_bytes(3, 1.5) == 4


def test_bytes_to_gib_round_trip() -> None:
    bytes_value = 5 * gmb.GIB
    gib = gmb.bytes_to_gib(bytes_value)
    assert gib == 5.0


# Increment 2: KV cache helpers.


def test_kv_cache_bytes_per_token_mqa() -> None:
    # MQA: 1 KV head, hidden size 4096, fp16 values.
    # head_dim = 4096, elements per token = 2 * 1 * 4096, bytes = *2.
    expected = 2 * 1 * 4096 * 2
    assert gmb.kv_cache_bytes_per_token(4096, 1, 2.0) == expected


def test_kv_cache_bytes_per_token_mha() -> None:
    # Full MHA: 32 KV heads, hidden size 4096, fp16 values.
    # head_dim = 4096 / 32 = 128, elements = 2 * 32 * 128, bytes = *2.
    expected = 2 * 32 * 128 * 2
    assert gmb.kv_cache_bytes_per_token(4096, 32, 2.0) == expected


def test_kv_cache_bytes_per_token_divisibility_check() -> None:
    with pytest.raises(ValueError):
        gmb.kv_cache_bytes_per_token(4097, 32, 2.0)


def test_kv_cache_bytes_total() -> None:
    per_token = gmb.kv_cache_bytes_per_token(4096, 1, 2.0)
    total = gmb.kv_cache_bytes(4096, 1, 2.0, max_tokens=2048)
    assert total == per_token * 2048


# Increment 3: serving peak budget.


def test_serving_peak_bytes_components() -> None:
    # Simple deterministic scenario to validate summation.
    weights = gmb.weight_memory_bytes(1_000_000, 2.0)  # 2_000_000 bytes
    kv = gmb.kv_cache_bytes(1024, 1, 2.0, max_tokens=100)  # 2 * 1 * 1024 * 2 * 100
    base = weights + kv
    transient_fraction = 0.25
    overhead = 10_000

    expected_transient = round(base * transient_fraction)
    expected_total = base + expected_transient + overhead

    result = gmb.serving_peak_bytes(
        parameter_count=1_000_000,
        bytes_per_parameter=2.0,
        hidden_size=1024,
        num_kv_heads=1,
        bytes_per_value=2.0,
        max_tokens=100,
        transient_fraction=transient_fraction,
        persistent_overhead_bytes=overhead,
    )

    assert result == expected_total
