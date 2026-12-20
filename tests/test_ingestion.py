from io import BytesIO
import pytest
from pypdf import PdfWriter
from reportlab.pdfgen import canvas
from src.ingestion.pdf_loader import load_pdf, PDFIngestionError
from src.ingestion.chunker import split_pages

def make_pdf(text="Attendance requirement is 75 percent."):
    buff=BytesIO(); c=canvas.Canvas(buff); c.drawString(40,250,text); c.save(); return buff.getvalue()

def test_unsupported_file_rejected():
    with pytest.raises(PDFIngestionError): load_pdf(b"x","note.txt")
def test_empty_file_rejected():
    with pytest.raises(PDFIngestionError): load_pdf(b"","x.pdf")
def test_corrupt_pdf_rejected():
    with pytest.raises(PDFIngestionError): load_pdf(b"not a pdf","x.pdf")
def test_pdf_extracts_text_with_page_number():
    pages=load_pdf(make_pdf(),"handbook.pdf")
    assert pages[0]["page"]==1 and "75 percent" in pages[0]["text"]
def test_chunk_metadata():
    chunks=split_pages([{"text":"A "*300,"page":2,"source":"handbook.pdf"}],chunk_size=150,chunk_overlap=20,document_id="abc")
    assert chunks and all(c.metadata["page"]==2 and c.metadata["document_id"]=="abc" for c in chunks)

def test_encrypted_pdf_rejected():
    writer=PdfWriter(); writer.add_blank_page(width=200,height=200); writer.encrypt("secret")
    buff=BytesIO(); writer.write(buff)
    with pytest.raises(PDFIngestionError,match="encrypted"):
        load_pdf(buff.getvalue(),"locked.pdf")
