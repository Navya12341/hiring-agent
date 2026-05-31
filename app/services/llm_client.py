"""
LLM Client factory.
Supports OpenAI (gpt-4o / gpt-4o-mini) and Google Gemini (gemini-2.5-flash).
Switch provider via the LLM_PROVIDER environment variable.
"""

import os
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel

from app.utils.logger import get_logger

logger = get_logger(__name__)

_llm_instance: Optional[BaseChatModel] = None


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
) -> BaseChatModel:
    """
    Return a LangChain-compatible LLM instance.

    Priority:
        1. provider / model args
        2. LLM_PROVIDER / LLM_MODEL env vars
        3. Defaults: openai / gpt-4o-mini

    Caches the instance for the process lifetime (singleton per process).
    """
    global _llm_instance
    if _llm_instance is not None:
        return _llm_instance

    provider = provider or os.getenv("LLM_PROVIDER", "gemini").lower()
    model = "gemini-2.5-flash"

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY is not set in the environment.")

        _llm_instance = ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key,
            max_retries=2,
        )
        logger.info(f"LLM initialised: OpenAI / {model}")

    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError("GOOGLE_API_KEY is not set in the environment.")

        _llm_instance = ChatGoogleGenerativeAI(
            model=model or "gemini-2.5-flash",
            temperature=temperature,
            google_api_key=api_key,
        )
        logger.info(f"LLM initialised: Google Gemini / {model}")

    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER='{provider}'. Use 'openai' or 'gemini'."
        )

    return _llm_instance
