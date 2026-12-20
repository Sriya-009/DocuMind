from unittest.mock import patch
from src.embeddings import get_embeddings

def test_embedding_factory_uses_local_model_configuration():
    with patch("src.embeddings.HuggingFaceEmbeddings") as factory:
        get_embeddings.cache_clear()
        get_embeddings()
        kwargs=factory.call_args.kwargs
        assert kwargs["model_kwargs"]["device"]=="cpu"
        assert kwargs["model_name"].endswith("all-MiniLM-L6-v2")
        get_embeddings.cache_clear()
