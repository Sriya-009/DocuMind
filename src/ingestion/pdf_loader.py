"""Bounded, page-preserving PDF extraction with optional OCR confidence reporting."""
from __future__ import annotations
from io import BytesIO
from pathlib import Path
import logging
import re
from pypdf import PdfReader
from .text_cleaner import clean_text
from src.config import settings

log=logging.getLogger(__name__)

class PDFIngestionError(ValueError):
    pass

def _normalize_ocr_line(value: str) -> str:
    return re.sub(r"\W+", " ", value.casefold(), flags=re.UNICODE).strip()

def _merge_text_without_duplicates(native_text: str, ocr_text: str) -> str:
    """Merge OCR lines with normalized and near-duplicate suppression."""
    from difflib import SequenceMatcher
    native=clean_text(native_text or "")
    ocr=clean_text(ocr_text or "")
    if not native:return ocr
    if not ocr:return native
    native_lines=[_normalize_ocr_line(line) for line in native.splitlines() if line.strip()]
    native_norm=" ".join(native_lines)
    kept=[]
    for line in ocr.splitlines():
        line=line.strip()
        key=_normalize_ocr_line(line)
        if not key:continue
        if key in native_norm or any(key in n or n in key for n in native_lines if min(len(key),len(n))>=12):
            continue
        if any(SequenceMatcher(None,key,n).ratio()>=0.92 for n in native_lines if min(len(key),len(n))>=18):
            continue
        kept.append(line)
    return clean_text(native+"\n"+"\n".join(kept)) if kept else native

def _reconstruct_ocr_lines(data:dict)->tuple[str,float]:
    """Rebuild Tesseract's block/paragraph/line structure and mean word confidence."""
    line_words={};scores=[]
    texts=data.get("text",[]);confs=data.get("conf",[])
    blocks=data.get("block_num",[]);pars=data.get("par_num",[]);lines=data.get("line_num",[])
    for pos,(word,conf) in enumerate(zip(texts,confs)):
        word=str(word).strip()
        try:score=float(conf)
        except (TypeError,ValueError):score=-1
        if word and score>=0:
            key=(blocks[pos] if pos<len(blocks) else 0,
                 pars[pos] if pos<len(pars) else 0,
                 lines[pos] if pos<len(lines) else pos)
            line_words.setdefault(key,[]).append(word);scores.append(score)
    text=clean_text("\n".join(" ".join(words) for words in line_words.values()))
    confidence=round(sum(scores)/len(scores),2) if scores else 0.0
    return text,confidence

def _extract_ruled_table_text(image_bytes:bytes,ocr_engine,timeout_seconds:int):
    """Best-effort OCR for ruled table regions that page-layout OCR may flatten."""
    try:
        import numpy as np
        from PIL import Image
        with Image.open(BytesIO(image_bytes)) as image:
            gray=np.asarray(image.convert("L"))
            dark=gray<100
            row_hits=np.where(dark.sum(axis=1)>gray.shape[1]*0.35)[0].tolist()
            col_hits=np.where(dark.sum(axis=0)>gray.shape[0]*0.20)[0].tolist()
            def clusters(values,gap=5):
                result=[]
                for value in values:
                    if not result or value-result[-1][-1]>gap:result.append([value])
                    else:result[-1].append(value)
                return result
            horizontal=clusters(row_hits);vertical=clusters(col_hits)
            if len(horizontal)<2 or len(vertical)<2:return "",None
            x0=max(0,vertical[0][0]-20);x1=min(gray.shape[1],vertical[-1][-1]+21)
            y0=max(0,horizontal[0][0]-20);y1=min(gray.shape[0],horizontal[-1][-1]+21)
            if (x1-x0)<gray.shape[1]*0.25 or (y1-y0)<gray.shape[0]*0.06:return "",None
            crop=image.crop((x0,y0,x1,y1))
            data=ocr_engine.image_to_data(crop,output_type=ocr_engine.Output.DICT,
                config="--psm 12",timeout=timeout_seconds)
            return _reconstruct_ocr_lines(data)
    except Exception as exc:
        log.warning("Ruled-table OCR pass unavailable (%s).",type(exc).__name__)
        return "",None

def load_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    if not filename.lower().endswith(".pdf"):raise PDFIngestionError("Only PDF files are supported.")
    if not file_bytes:raise PDFIngestionError("The uploaded PDF is empty.")
    if len(file_bytes)>settings.max_upload_mb*1024*1024:raise PDFIngestionError(f"PDF exceeds the {settings.max_upload_mb} MB upload limit.")
    if not file_bytes.startswith(b"%PDF-"):raise PDFIngestionError("Invalid PDF file signature.")
    try:reader=PdfReader(BytesIO(file_bytes),strict=True)
    except Exception as exc:raise PDFIngestionError(f"Could not read PDF: {exc}") from exc
    if reader.is_encrypted:
        try:result=reader.decrypt("")
        except Exception:result=0
        if not result:raise PDFIngestionError("This PDF is encrypted or password-protected.")
    if not reader.pages:raise PDFIngestionError("The PDF contains no pages.")
    if len(reader.pages)>settings.max_pdf_pages:raise PDFIngestionError(f"PDF exceeds the {settings.max_pdf_pages}-page limit.")

    fitz_doc=None;ocr_engine=None
    if settings.ocr_enabled:
        try:
            import fitz, pytesseract
            fitz_doc=fitz.open(stream=file_bytes,filetype="pdf")
            ocr_engine=pytesseract
        except Exception as exc:log.warning("OCR unavailable for %s: %s",filename,exc)

    pages=[]
    try:
        for index,page in enumerate(reader.pages,1):
            try:native=clean_text(page.extract_text() or "")
            except Exception as exc:raise PDFIngestionError(f"Could not extract page {index}: {exc}") from exc
            text=native;confidence=None;ocr_used=False
            if fitz_doc is not None and ocr_engine is not None:
                try:
                    page_obj=fitz_doc[index-1]
                    has_images=bool(page_obj.get_images(full=True))
                    if not native or len(native)<120 or has_images:
                        rect=page_obj.rect
                        area=max(1.0,float(rect.width)*float(rect.height))
                        memory_pixel_cap=max(100000,settings.ocr_max_memory_mb*1024*1024//8)
                        pixel_cap=min(settings.ocr_max_pixels,memory_pixel_cap)
                        scale=min(2.0,(pixel_cap/area)**0.5)
                        pix=page_obj.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False)
                        if pix.width*pix.height>pixel_cap:
                            raise PDFIngestionError(f"OCR memory/pixel limit exceeded on page {index}.")
                        from PIL import Image
                        import io
                        image_bytes=pix.tobytes("png")
                        with Image.open(io.BytesIO(image_bytes)) as image_obj:
                            try:
                                data=ocr_engine.image_to_data(image_obj,output_type=ocr_engine.Output.DICT,
                                    config="--psm 3",timeout=settings.ocr_timeout_seconds)
                            except RuntimeError as timeout_exc:
                                # One bounded lower-resolution retry; never retry indefinitely.
                                retry_scale=max(0.5,scale*0.65)
                                retry_pix=page_obj.get_pixmap(matrix=fitz.Matrix(retry_scale,retry_scale),alpha=False)
                                retry_cap=min(pixel_cap,max(100000,int(pixel_cap*0.5)))
                                if retry_pix.width*retry_pix.height>retry_cap:
                                    raise timeout_exc
                                with Image.open(io.BytesIO(retry_pix.tobytes("png"))) as retry_image:
                                    data=ocr_engine.image_to_data(retry_image,output_type=ocr_engine.Output.DICT,
                                        config="--psm 3",timeout=max(5,settings.ocr_timeout_seconds//2))
                        ocr_text,confidence=_reconstruct_ocr_lines(data)
                        # A low-confidence page may be a dense table. Try Tesseract's
                        # uniform-block segmentation once and keep whichever is clearer.
                        if confidence<settings.ocr_min_confidence:
                            try:
                                with Image.open(io.BytesIO(image_bytes)) as table_image:
                                    table_data=ocr_engine.image_to_data(table_image,output_type=ocr_engine.Output.DICT,
                                        config="--psm 6",timeout=max(5,settings.ocr_timeout_seconds//2))
                                table_text,table_confidence=_reconstruct_ocr_lines(table_data)
                                if table_text and table_confidence>confidence:
                                    ocr_text,confidence=table_text,table_confidence
                            except Exception as table_exc:
                                log.warning("Alternate OCR layout failed on page %s (%s).",index,type(table_exc).__name__)
                        table_text,table_confidence=_extract_ruled_table_text(
                            image_bytes,ocr_engine,max(5,settings.ocr_timeout_seconds//2))
                        if table_text:
                            ocr_text=_merge_text_without_duplicates(ocr_text,table_text)
                            if table_confidence is not None:
                                confidence=round((confidence+table_confidence)/2,2)
                        if ocr_text:
                            text=_merge_text_without_duplicates(native,ocr_text)
                            ocr_used=True
                except Exception as exc:
                    if not native:raise PDFIngestionError(f"OCR failed or timed out on page {index}: {exc}") from exc
                    log.warning("OCR failed on page %s of %s; keeping native text (%s).",index,Path(filename).name,type(exc).__name__)
            if text:
                pages.append({"text":text,"page":index,"source":Path(filename).name,
                    "ocr_used":ocr_used,"ocr_confidence":confidence,
                    "ocr_low_confidence":bool(ocr_used and confidence is not None and confidence<settings.ocr_min_confidence),
                    "ocr_warning":("low_confidence" if ocr_used and confidence is not None and confidence<settings.ocr_min_confidence else "")})
    finally:
        if fitz_doc is not None:fitz_doc.close()
    if not pages:raise PDFIngestionError("No extractable text was found. Enable OCR for scanned PDFs.")
    return pages
