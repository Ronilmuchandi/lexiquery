# Logs tokens and latency of every LLM call to a local JSONL file.
import json
import os
import time

LOG_PATH = "data/outputs/llm_calls.jsonl"

# Fill these from Groq's pricing page (USD per 1M tokens).
# While they are None, cost is not computed; I won't guess prices.
PRICE_PER_M_INPUT = None
PRICE_PER_M_OUTPUT = None


def log_call(model, response, latency_s):
    """Append one record per LLM call. Never raises, so it can't break the app."""
    try:
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        cost = None
        if PRICE_PER_M_INPUT is not None and PRICE_PER_M_OUTPUT is not None:
            cost = (prompt_tokens / 1e6 * PRICE_PER_M_INPUT
                    + completion_tokens / 1e6 * PRICE_PER_M_OUTPUT)
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "latency_s": round(latency_s, 2),
            "cost_usd": cost,
        }
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")
    except Exception:
        pass
