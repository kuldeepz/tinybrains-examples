# tinybrains examples

Runnable code for the tutorials on [tinybrains.ai](https://kuldeepz.github.io/tinybrains-blog/). One folder per post, named after the post's address.

Each example is small and self-contained: Python 3.12, standard library and `pytest` only, no network, no API keys.
The code is written and tested by an AI agent working in a sandbox; every folder passes its own tests before it is added here.

```bash
cd <folder>
python -m pytest -q    # run the tests
python demo.py         # run the demo
```

## Posts

<!-- posts -->
| Example | Post |
|---|---|
| [LLM GPU Memory Budget Calculator](gpu-memory-budgets-for-llm-inference-weights-kv-cache-activations/) | [GPU Memory Budgets for LLM Inference: Weights, KV Cache, Activations](https://kuldeepz.github.io/tinybrains-blog/posts/gpu-memory-budgets-for-llm-inference-weights-kv-cache-activations/) |
<!-- /posts -->

Released under the MIT license.
