from io import BytesIO
from pathlib import Path
import os
import shutil


def read_pdf_pages(pdf_path, page_numbers, dpi=220, language="eng"):

    try:
        import pymupdf as fitz
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "PDF OCR needs PyMuPDF, pytesseract, and Pillow. Install the project "
            "requirements with: pip install -r requirements.txt"
        ) from exc

    extracted = {}
    scale = dpi / 72
    with fitz.open(str(Path(pdf_path))) as pdf:
        for page_number in page_numbers:
            page_index = page_number - 1
            if page_index < 0 or page_index >= len(pdf):
                continue
            page = pdf[page_index]

            if not page.get_images(full=True):
                continue

            tesseract_cmd = os.getenv("TESSERACT_CMD", "").strip()
            if tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
            elif not shutil.which("tesseract"):
                raise RuntimeError(
                    "Tesseract OCR is not installed or not on PATH. Install Tesseract OCR, "
                    "restart the terminal, or set TESSERACT_CMD in .env to tesseract.exe."
                )

            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale),
                colorspace=fitz.csRGB,
                alpha=False,
            )
            image = Image.open(BytesIO(pixmap.tobytes("png")))
            text = pytesseract.image_to_string(image, lang=language)
            if text and text.strip():
                extracted[page_number] = text.strip()
    return extracted
