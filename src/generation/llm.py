"""Gemini chat model factory."""
from functools import lru_cache
from src.config import settings
@lru_cache(maxsize=1)
def get_llm():
    if not settings.gemini_api_key or settings.gemini_api_key=="your_gemini_api_key_here": raise RuntimeError("GEMINI_API_KEY is missing. Add your key to the project .env file.")
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise RuntimeError("Gemini integration is not installed. Run pip install -r requirements.txt.") from exc
    return ChatGoogleGenerativeAI(model=settings.gemini_model,google_api_key=settings.gemini_api_key,temperature=0.1,max_retries=settings.gemini_max_retries,timeout=settings.gemini_timeout_seconds)
