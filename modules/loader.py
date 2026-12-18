from pathlib import Path
from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader
from modules.ocr_reader import read_pdf_pages

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def load_file(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")
    if suffix == ".pdf":
        pages = []
        pages_needing_ocr = []
        for number, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(Document(page_content=text, metadata={"source": path.name, "page": number}))
            else:
                pages_needing_ocr.append(number)


        if pages_needing_ocr:
            ocr_text_by_page = read_pdf_pages(path, pages_needing_ocr)
            pages.extend(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "page": number, "ocr": True},
                )
                for number, text in ocr_text_by_page.items()
            )
            pages.sort(key=lambda document: document.metadata["page"])
        return pages
    if suffix == ".docx":
        doc = DocxDocument(str(path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        text += "\n" + "\n".join(" | ".join(cell.text for cell in row.cells) for table in doc.tables for row in table.rows)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return []
    return [Document(page_content=text, metadata={"source": path.name})]


def load_folder(folder):
    folder = Path(folder)
    documents = []
    if not folder.exists():
        return documents
    for path in sorted(folder.rglob("*")):
        if (
            path.is_file()
            and not path.name.startswith("~$")
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
            and path.stat().st_size > 0
        ):
            documents.extend(load_file(path))
    return documents
