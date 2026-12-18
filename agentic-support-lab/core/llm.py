"""Pick the chat model: the offline demo model, or any provider via LangChain's init_chat_model."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

# provider -> (default model, env var holding the key, pip package)
PROVIDERS = {
    "demo": ("scripted-offline", None, None),
    "openai": ("gpt-4o-mini", "OPENAI_API_KEY", "langchain-openai"),
    "anthropic": ("claude-sonnet-4-5", "ANTHROPIC_API_KEY", "langchain-anthropic"),
    "google_genai": ("gemini-2.5-flash", "GOOGLE_API_KEY", "langchain-google-genai"),
    "groq": ("llama-3.3-70b-versatile", "GROQ_API_KEY", "langchain-groq"),
    "ollama": ("llama3.1", None, "langchain-ollama"),
}


def default_provider() -> str:
    env = os.getenv("LLM_PROVIDER")
    if env in PROVIDERS:
        return env
    return "openai" if os.getenv("OPENAI_API_KEY") else "demo"


def get_llm(provider: str = "demo", model: str | None = None, temperature: float = 0.0):
    """Return a LangChain chat model. 'demo' needs no key and no network."""
    if provider == "demo":
        from core.demo_model import DemoChatModel
        return DemoChatModel()
    from langchain.chat_models import init_chat_model
    model = model or PROVIDERS[provider][0]
    kwargs = {"temperature": temperature}
    if provider != "ollama":
        kwargs["timeout"] = 60
        kwargs["max_retries"] = 3  # built-in retry with backoff for 429s / 5xx
    return init_chat_model(f"{provider}:{model}", **kwargs)
