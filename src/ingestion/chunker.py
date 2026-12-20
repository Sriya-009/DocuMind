"""Chunk page text without losing source and page metadata."""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config import settings

def split_pages(pages,document_id,chunk_size=None,chunk_overlap=None):
    size=chunk_size or settings.chunk_size
    overlap=settings.chunk_overlap if chunk_overlap is None else chunk_overlap
    if size < 100 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid chunk size/overlap configuration.")
    splitter=RecursiveCharacterTextSplitter(chunk_size=size,chunk_overlap=overlap,
        separators=["\n\n","\n",". "," ",""])
    output=[]
    for page in pages:
        chunks=splitter.split_text(page["text"])
        for index,chunk in enumerate(chunks):
            metadata={"document_id":document_id,"source":page["source"],"page":int(page["page"]),
                "chunk_index":index,"chunk_id":f"{document_id}:{page['page']}:{index}"}
            # Preserve scalar source metadata through retrieval and citation rendering.
            for key,value in page.items():
                if key in {"text","source","page"} or value is None:continue
                if isinstance(value,(str,int,float,bool)):metadata[key]=value
            output.append(Document(page_content=chunk,metadata=metadata))
    return output
