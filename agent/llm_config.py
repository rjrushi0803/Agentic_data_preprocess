"""
LLM configuration loader.

Supports multiple backends:
  • ollama  — local models via Ollama (default)
  • vllm    — self-hosted vLLM inference server

All backends are accessed through the OpenAI-compatible API,
so we always use ChatOpenAI from langchain_openai.
"""

import os
from langchain_openai import ChatOpenAI
from langchain_core.callbacks import BaseCallbackHandler
from langsmith import Client


# ─────────────────────────────────────────────────────────────
# LangSmith callback for token/call monitoring
# ─────────────────────────────────────────────────────────────
class LangSmithMonitor(BaseCallbackHandler):
    """Custom callback to track LLM-specific metrics in LangSmith."""

    def __init__(self):
        self.client = Client()
        self.token_count = 0
        self.call_count = 0

    def on_llm_end(self, response, **kwargs):
        self.call_count += 1
        if hasattr(response, "usage_metadata"):
            self.token_count += response.usage_metadata.get("input_tokens", 0)
            self.token_count += response.usage_metadata.get("output_tokens", 0)

    def on_llm_error(self, error, **kwargs):
        print(f"❌ LLM Error: {error}")


# ─────────────────────────────────────────────────────────────
# Provider configurations
# ─────────────────────────────────────────────────────────────
_PROVIDER_CONFIGS = {
    "ollama": {
        #"model": os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        "model": os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key": "ollama",
        "temperature": 0,
        "top_p": 0.9,
        "max_tokens": 4096,
    },
    "vllm": {
        "model": os.getenv("VLLM_MODEL", "Qwen/Qwen3-8B"),
        "base_url": os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
        "api_key": "EMPTY",
        "temperature": 0,
        "top_p": 0.9,
        "max_tokens": 4096,
    },
}


def load_llm(provider: str = "ollama", enable_monitoring: bool = False) -> ChatOpenAI:
    """
    Load a ChatOpenAI instance configured for the given provider.

    Parameters
    ----------
    provider : str
        One of 'ollama' or 'vllm'.
    enable_monitoring : bool
        If True, attach LangSmith monitoring callback.

    Returns
    -------
    ChatOpenAI
        Ready-to-use LLM instance.
    """
    if provider not in _PROVIDER_CONFIGS:
        raise ValueError(
            f"Unknown provider '{provider}'. Choose from: {list(_PROVIDER_CONFIGS.keys())}"
        )

    cfg = _PROVIDER_CONFIGS[provider]

    kwargs = {
        "model": cfg["model"],
        "base_url": cfg["base_url"],
        "api_key": cfg["api_key"],
        "temperature": cfg.get("temperature", 0),
        "top_p": cfg.get("top_p", 0.9),
        "max_tokens": cfg.get("max_tokens", 4096),
    }

    if enable_monitoring:
        kwargs["callbacks"] = [LangSmithMonitor()]

    return ChatOpenAI(**kwargs)
