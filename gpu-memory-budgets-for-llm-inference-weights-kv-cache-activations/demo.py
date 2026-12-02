"""Demo for the GPU memory budget helper.

Prints a GiB table for a few serving envelopes on a 24 GiB GPU.
"""

from __future__ import annotations

from typing import Iterable, Tuple

import gpu_memory_budget as gmb

GPU_CAPACITY_GIB = 24.0


def format_row(columns: Iterable[str], widths: Iterable[int]) -> str:
    parts = []
    for col, width in zip(columns, widths):
        parts.append(col.ljust(width))
    return " | ".join(parts)


def scenario_rows() -> Iterable[Tuple[str, float, float, float, float]]:
    """Yield demo scenarios: name and key GiB components.

    For each scenario we compute weights, KV cache, transient, and total.
    """

    scenarios = [
        {
            "name": "7B fp16, short context",
            "params": 7_000_000_000,
            "bpp": 2.0,
            "hidden_size": 4096,
            "num_kv_heads": 32,
            "bpv": 2.0,
            "max_tokens": 2048,
            "transient_fraction": 0.20,
            "overhead_bytes": int(1.0 * gmb.GIB),
        },
        {
            "name": "7B int8, long context",
            "params": 7_000_000_000,
            "bpp": 1.0,
            "hidden_size": 4096,
            "num_kv_heads": 32,
            "bpv": 2.0,
            "max_tokens": 8192,
            "transient_fraction": 0.25,
            "overhead_bytes": int(1.5 * gmb.GIB),
        },
        {
            "name": "13B fp16, medium context",
            "params": 13_000_000_000,
            "bpp": 2.0,
            "hidden_size": 5120,
            "num_kv_heads": 40,
            "bpv": 2.0,
            "max_tokens": 4096,
            "transient_fraction": 0.20,
            "overhead_bytes": int(2.0 * gmb.GIB),
        },
    ]

    for s in scenarios:
        weights_bytes = gmb.weight_memory_bytes(s["params"], s["bpp"])
        kv_bytes = gmb.kv_cache_bytes(
            s["hidden_size"], s["num_kv_heads"], s["bpv"], s["max_tokens"]
        )
        total_bytes = gmb.serving_peak_bytes(
            parameter_count=s["params"],
            bytes_per_parameter=s["bpp"],
            hidden_size=s["hidden_size"],
            num_kv_heads=s["num_kv_heads"],
            bytes_per_value=s["bpv"],
            max_tokens=s["max_tokens"],
            transient_fraction=s["transient_fraction"],
            persistent_overhead_bytes=s["overhead_bytes"],
        )

        weights_gib = gmb.bytes_to_gib(weights_bytes)
        kv_gib = gmb.bytes_to_gib(kv_bytes)
        total_gib = gmb.bytes_to_gib(total_bytes)
        transient_gib = total_gib - (weights_gib + kv_gib + s["overhead_bytes"] / gmb.GIB)

        yield (
            s["name"],
            weights_gib,
            kv_gib,
            transient_gib,
            total_gib,
        )


def main() -> None:
    headers = ["Scenario", "Weights GiB", "KV GiB", "Transient GiB", "Peak GiB", "Headroom GiB"]
    widths = [24, 13, 10, 14, 10, 13]

    print(format_row(headers, widths))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))

    for name, weights_gib, kv_gib, transient_gib, total_gib in scenario_rows():
        headroom = GPU_CAPACITY_GIB - total_gib
        cols = [
            name,
            f"{weights_gib:6.2f}",
            f"{kv_gib:6.2f}",
            f"{transient_gib:6.2f}",
            f"{total_gib:6.2f}",
            f"{headroom:6.2f}",
        ]
        print(format_row(cols, widths))

    print()
    print(
        "Takeaway: KV cache and transient buffers can rival weights, so context "
        "length and precision choices strongly shape how much of a 24 GiB GPU "
        "you can safely use."
    )


if __name__ == "__main__":
    main()
