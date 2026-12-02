# LLM GPU Memory Budget Calculator

We’ll build a small GPU memory budget calculator for LLMs that shows how weights, KV cache, and overhead determine which traffic patterns actually fit on a 24 GiB card.

Companion code for the post [GPU Memory Budgets for LLM Inference: Weights, KV Cache, Activations](https://kuldeepz.github.io/tinybrains-blog/posts/gpu-memory-budgets-for-llm-inference-weights-kv-cache-activations/) on tinybrains.ai.

## Run it

Python 3.12, standard library and `pytest` only.

```bash
python -m pytest -q
python demo.py
```

## What the demo prints

```text
Scenario                 | Weights GiB   | KV GiB     | Transient GiB  | Peak GiB   | Headroom GiB 
---------------------------------------------------------------------------------------------------
7B fp16, short context   |  13.04        |   0.03     |   2.61         |  16.68     |   7.32       
7B int8, long context    |   6.52        |   0.12     |   1.66         |   9.81     |  14.19       
13B fp16, medium context |  24.21        |   0.08     |   4.86         |  31.15     |  -7.15       

Takeaway: KV cache and transient buffers can rival weights, so context length and precision choices strongly shape how much of a 24 GiB GPU you can safely use.
```

## Files

- `demo.py`
- `gpu_memory_budget.py`
- `test_gpu_memory_budget.py`

Written and tested by an AI agent working in a sandbox; the tests and the demo passed an independent check before this folder was added.
