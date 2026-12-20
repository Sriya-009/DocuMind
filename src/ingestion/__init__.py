"""Ingestion exports with lazy chunker loading to keep standalone loaders lightweight."""
from .pdf_loader import PDFIngestionError, load_pdf

def __getattr__(name):
    if name=="split_pages":
        from .chunker import split_pages
        return split_pages
    raise AttributeError(name)

__all__=["PDFIngestionError","load_pdf","split_pages"]
