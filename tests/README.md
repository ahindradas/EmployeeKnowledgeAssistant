# Module test guide

Run these commands from the project root (`outputs`) in PowerShell. Activate the virtual environment first:

```powershell
.\.venv\Scripts\Activate.ps1
```

The tests use Python's built-in `unittest` runner. They do not require API keys, call hosted models, or modify the Chroma database.

## Check your own document manually

Run the interactive checker from the project root:

```powershell
python tests/manual_document_check.py
```

When prompted, paste the full path to one PDF, DOCX, or TXT file. For example:

```text
C:\Users\ahind\Documents\policy.pdf
```

The checker reports how much text was extracted, whether OCR ran on any PDF pages, and how many chunks were created. It then optionally asks for a search query and displays matching chunks from local BM25 search. Press Enter at that prompt to skip searching.

This manual check does not write to Chroma or call an LLM. Scanned PDFs require Tesseract OCR installed and `TESSERACT_CMD` configured in `.env` (or Tesseract available on `PATH`).

## Run all tests

```powershell
python -m unittest discover -s tests -v
```

## Test one module at a time

| Project module | Test command | What it checks |
|---|---|---|
| `modules.loader` | `python -m unittest discover -s tests -p "test_loader.py" -v` | Loads TXT and DOCX text and tables, calls OCR for textless PDF pages, and skips empty or unsupported files during folder loading. Use the manual checker above to process your own file. |
| `modules.ocr_reader` | `python -m unittest discover -s tests -p "test_ocr_reader.py" -v` | Skips pages without embedded images, reports a missing Tesseract executable, and returns mocked OCR text when configured. Use the manual checker above to run real OCR on your PDF. |
| `modules.splitter` | `python -m unittest discover -s tests -p "test_splitter.py" -v` | Splits long documents, preserves source/page metadata, and assigns chunk indexes. |
| `modules.memory` | `python -m unittest discover -s tests -p "test_memory.py" -v` | Saves a conversation turn, reads/formats history, and clears a session. |
| `modules.utils` | `python -m unittest discover -s tests -p "test_utils.py" -v` | Reads project configuration and checks provider-key lookup/readiness behavior. |
| `modules.embedder` | `python -m unittest discover -s tests -p "test_embedder.py" -v` | Checks provider embedding configuration, missing-key handling, stable document IDs, and empty input. Chroma is mocked. |
| `modules.retriever` | `python -m unittest discover -s tests -p "test_retriever.py" -v` | Checks token normalization, query expansion, hybrid ranking, and empty-corpus behavior. Vector search is mocked; BM25 runs locally. |
| `modules.rag_chain` | `python -m unittest discover -s tests -p "test_rag_chain.py" -v` | Checks greetings, memory-recall detection, query expansion/fallback, and that retrieved text reaches the answer prompt. The chat model is mocked. |

## Manual OCR check with a real scanned PDF

The OCR unit tests mock image recognition; they do not verify recognition quality. To check the installed OCR engine end to end:

1. Install the Python requirements: `pip install -r requirements.txt`.
2. Install Tesseract OCR for Windows. Confirm `TESSERACT_CMD` in `.env` points to the actual `tesseract.exe` path, or make Tesseract available on `PATH`.
3. Restart the terminal and Streamlit so the `.env` setting is loaded.
4. Upload a scanned PDF whose pages contain images rather than selectable text, then click **Index documents**.
5. Ask a question whose answer appears on a scanned page. Check the answer and source filename.

The unit tests cover module behavior in isolation. A real end-to-end check also depends on the installed Tesseract executable, OCR language data, document image quality, and the selected embedding/chat provider.
