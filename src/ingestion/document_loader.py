"""Common page-preserving loader interface for PDF, DOCX, TXT, CSV, XLSX and PPTX."""
from pathlib import Path
from src.ingestion.text_cleaner import clean_text
from src.ingestion.pdf_loader import load_pdf
from src.config import settings
class DocumentLoadError(ValueError):pass
def load_document(file_bytes:bytes,filename:str):
    ext=Path(filename).suffix.lower()
    if ext==".pdf":return load_pdf(file_bytes,filename)
    if not file_bytes:raise DocumentLoadError("The uploaded document is empty.")
    text_pages=[]
    try:
        if ext==".txt":
            text=file_bytes.decode("utf-8-sig")
            text_pages=[{"text":clean_text(text),"page":1,"source":Path(filename).name}]
        elif ext==".docx":
            from docx import Document
            from io import BytesIO
            doc=Document(BytesIO(file_bytes));sections=[];current_heading="Document";parts=[]
            def serialize_table(table,depth=0):
                rows=[]
                for row in table.rows:
                    cells=[]
                    for cell in row.cells:
                        cell_parts=[p.text.strip() for p in cell.paragraphs if p.text.strip()]
                        for nested in cell.tables:
                            cell_parts.append(serialize_table(nested,depth+1))
                        cells.append(" / ".join(cell_parts))
                    rows.append("  "*depth+" | ".join(cells))
                return "\n".join(rows)
            def flush_section():
                if parts:
                    sections.append({"text":clean_text("\n".join(parts)),"page":len(sections)+1,
                        "source":Path(filename).name,"source_location":f"Heading: {current_heading}"})
                    parts.clear()
            # Preserve section headers and footers as explicit source locations.
            for section_index,section in enumerate(doc.sections,1):
                for label,container in (("Header",section.header),("Footer",section.footer)):
                    value="\n".join(p.text for p in container.paragraphs if p.text.strip())
                    header_tables=[serialize_table(table) for table in container.tables]
                    if header_tables:value=(value+"\n" if value else "")+"\n".join(header_tables)
                    if value.strip():
                        sections.append({"text":clean_text(value),"page":len(sections)+1,
                            "source":Path(filename).name,"source_location":f"{label}, section {section_index}"})
            for block in doc.element.body:
                tag=block.tag.rsplit("}",1)[-1]
                if tag=="p":
                    from docx.text.paragraph import Paragraph
                    paragraph=Paragraph(block,doc)
                    value=paragraph.text.strip()
                    if not value:continue
                    style=(paragraph.style.name or "") if paragraph.style else ""
                    if style.lower().startswith("heading") or style.lower()=="title":
                        flush_section();current_heading=value
                        import re
                        level_match=re.search(r"heading\s+(\d+)",style,flags=re.I)
                        level=max(1,min(6,int(level_match.group(1)))) if level_match else 1
                        parts.append("#"*level+" "+value)
                    else:parts.append(value)
                elif tag=="tbl":
                    from docx.table import Table
                    table=Table(block,doc)
                    table_text=serialize_table(table)
                    if table_text.strip():
                        flush_section()
                        table_number=len([x for x in sections if str(x.get("source_location","")).startswith("Table ")])+1
                        sections.append({"text":clean_text("DOCX TABLE\n"+table_text),
                            "page":len(sections)+1,"source":Path(filename).name,
                            "source_location":f"Table {table_number} under {current_heading}"})
            flush_section()
            text_pages=sections
        elif ext==".csv":
            import pandas as pd
            from io import BytesIO
            # Detect common encodings and delimiters without loading the whole file.
            import csv
            sample=file_bytes[:65536]
            decoded=None
            for encoding in ("utf-8-sig","utf-8","cp1252","latin-1"):
                try:decoded=sample.decode(encoding);chosen_encoding=encoding;break
                except UnicodeDecodeError:continue
            if decoded is None:raise DocumentLoadError("CSV encoding could not be detected.")
            try:delimiter=csv.Sniffer().sniff(decoded,delimiters=",;\t|").delimiter
            except csv.Error:delimiter=","
            # Chunk large CSVs into bounded row groups instead of loading an unbounded table.
            for i,frame in enumerate(pd.read_csv(BytesIO(file_bytes),dtype=str,keep_default_na=False,
                    encoding=chosen_encoding,sep=delimiter,chunksize=1000,on_bad_lines="error"),1):
                text="CSV rows "+str((i-1)*1000+1)+"-"+str((i-1)*1000+len(frame))+"\n"+frame.to_csv(index=False)
                text_pages.append({"text":clean_text(text),"page":i,"source":Path(filename).name,
                    "source_location":f"CSV rows {(i-1)*1000+1}-{(i-1)*1000+len(frame)}",
                    "row_start":(i-1)*1000+1,"row_end":(i-1)*1000+len(frame)})
        elif ext==".xlsx":
            from openpyxl import load_workbook
            from io import BytesIO
            book=load_workbook(BytesIO(file_bytes),read_only=True,data_only=True)
            formula_book=None
            try:
                formula_book=load_workbook(BytesIO(file_bytes),read_only=True,data_only=False)
                page_number=0
                for sheet in book.worksheets:
                    formula_sheet=formula_book[sheet.title]
                    rows=sheet.iter_rows()
                    formula_rows=formula_sheet.iter_rows()
                    headers=next(rows,None);next(formula_rows,None)
                    if headers is None:continue
                    header=[str(cell.value) if cell.value is not None else "" for cell in headers]
                    batch=[];row_start=2
                    for row_index,(row,formula_row) in enumerate(zip(rows,formula_rows),2):
                        values=[]
                        for col_index,cell in enumerate(row):
                            formula_cell=formula_row[col_index] if col_index<len(formula_row) else None
                            formula_value=formula_cell.value if formula_cell is not None else None
                            value=cell.value
                            label=header[col_index] if col_index<len(header) and header[col_index] else "Column "+str(col_index+1)
                            number_format=getattr(formula_cell,"number_format","General")
                            if isinstance(formula_value,str) and formula_value.startswith("="):
                                rendered=(f"[formula: {formula_value}; cached value unavailable]" if value is None
                                          else f"{value} [formula: {formula_value}]")
                            elif value is not None:
                                rendered=value.isoformat() if hasattr(value,"isoformat") else str(value)
                            else:continue
                            values.append(f"{label}: {rendered} [format: {number_format}]")
                        batch.append(" | ".join(values))
                        if len(batch)>=500:
                            page_number+=1
                            text=f"Sheet: {sheet.title}\nColumns: {' | '.join(header)}\nRows {row_start}-{row_index}:\n"+"\n".join(batch)
                            text_pages.append({"text":clean_text(text),"page":page_number,"source":Path(filename).name,
                                "source_location":f"Sheet {sheet.title}, rows {row_start}-{row_index}",
                                "sheet":sheet.title,"row_start":row_start,"row_end":row_index})
                            batch=[];row_start=row_index+1
                    if batch:
                        page_number+=1;row_end=row_start+len(batch)-1
                        text=f"Sheet: {sheet.title}\nColumns: {' | '.join(header)}\nRows {row_start}-{row_end}:\n"+"\n".join(batch)
                        text_pages.append({"text":clean_text(text),"page":page_number,"source":Path(filename).name,
                            "source_location":f"Sheet {sheet.title}, rows {row_start}-{row_end}",
                            "sheet":sheet.title,"row_start":row_start,"row_end":row_end})
            finally:
                book.close()
                if formula_book is not None:formula_book.close()
        elif ext==".pptx":
            from pptx import Presentation
            from io import BytesIO
            deck=Presentation(BytesIO(file_bytes))
            for i,slide in enumerate(deck.slides,1):
                parts=[]
                for shape in slide.shapes:
                    if getattr(shape,"has_text_frame",False):
                        for paragraph in shape.text_frame.paragraphs:
                            if paragraph.text.strip():
                                parts.append(("  "*max(0,paragraph.level))+paragraph.text)
                    if getattr(shape,"has_table",False):
                        parts.extend(" | ".join(cell.text for cell in row.cells) for row in shape.table.rows)
                    if getattr(shape,"has_chart",False):
                        chart=shape.chart
                        if chart.has_title and chart.chart_title.text_frame.text.strip():
                            parts.append("Chart title: "+chart.chart_title.text_frame.text.strip())
                        for series in chart.series:
                            try:
                                points=", ".join(f"{point.category.label}: {point.value}" for point in series.points)
                            except Exception:
                                points=", ".join(str(value) for value in series.values)
                            parts.append(f"Chart series {series.name}: {points}")
                try:
                    if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
                        parts.append("Speaker notes: "+slide.notes_slide.notes_text_frame.text)
                except Exception:
                    pass
                text_pages.append({"text":clean_text("\n".join(parts)),"page":i,"source":Path(filename).name,"source_location":f"Slide {i}"})
        else:raise DocumentLoadError(f"Unsupported format: {ext}")
    except DocumentLoadError:raise
    except Exception as exc:raise DocumentLoadError(f"Could not parse {filename}: {exc}") from exc
    pages=[p for p in text_pages if p["text"]]
    if len(pages)>settings.max_pdf_pages:raise DocumentLoadError(f"Document exceeds the {settings.max_pdf_pages}-page/sheet limit.")
    if not pages:raise DocumentLoadError("No extractable text was found.")
    return pages
