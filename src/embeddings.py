"""Local Hugging Face embedding model."""
from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import settings
@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=settings.hf_embedding_model, model_kwargs={"device":"cpu"}, encode_kwargs={"normalize_embeddings":True})
