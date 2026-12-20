import pytest
from src.config import Settings
def test_chunk_overlap_validation():
    with pytest.raises(ValueError,match="smaller than CHUNK_SIZE"):
        Settings(chunk_size=100,chunk_overlap=100)
def test_project_paths_are_absolute():
    from src.config import settings
    assert settings.upload_dir.is_absolute() and settings.chroma_dir.is_absolute()
