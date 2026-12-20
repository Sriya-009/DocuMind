"""Check Python target, core dependencies, optional loaders and local config."""
import importlib,sys,shutil
from src.config import settings
def main():
    failures=[]
    if sys.version_info[:3]!=(3,14,6):failures.append(f"Expected Python 3.14.6, found {sys.version.split()[0]}")
    required=("streamlit","pypdf","langchain_core","langgraph","langchain_chroma","langchain_huggingface","langchain_google_genai","chromadb","sentence_transformers","torch")
    for module in required:
        try:importlib.import_module(module)
        except Exception as exc:failures.append(f"{module}: {exc}")
    optional=("docx","pandas","openpyxl","pptx","fitz","pytesseract","PIL")
    for module in optional:
        try:importlib.import_module(module)
        except Exception as exc:print(f"OPTIONAL: {module} not available: {exc}")
    if settings.ocr_enabled and not shutil.which("tesseract"):
        failures.append("OCR_ENABLED=true but the Tesseract executable is not on PATH.")
    if not settings.gemini_api_key:print("WARNING: GEMINI_API_KEY is not configured.")
    if failures:
        print("Setup check FAILED:")
        for issue in failures:print(" -",issue)
        return 1
    print("Setup check passed. This does not test live Gemini quota, model downloads or end-to-end ingestion.")
    return 0
if __name__=="__main__":raise SystemExit(main())
