# Employee Knowledge Assistant

A Streamlit app for asking questions about locally uploaded workplace documents. Answers use retrieved document content and show source filenames.

## 1. Prerequisites

- **Python 3.11 (64-bit)**, with **Add Python to PATH** selected during installation.
- **Visual Studio Code**.
- **Tesseract OCR 5.x** (optional; needed only for scanned PDFs).

## 2. Open the project

1. Extract the project ZIP to a folder you can write to, for example `C:\Users\YourName\Documents\EmployeeKnowledgeAssistant`.
2. In VS Code, select **File → Open Folder** and open the extracted project folder.
3. Select **Terminal → New Terminal**. The terminal should open in the project folder.
4. Check that the folder contains `app`, `config`, `data`, `modules`, `vectorstores`, `requirements.txt`, and `README.md`.

## 3. Create an environment and install packages

Run these commands in the VS Code PowerShell terminal from the project folder:

```powershell
py -3.11 --version
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The environment keeps this project's Python packages separate from other projects. Package installation may take several minutes, and the cross-encoder model downloads the first time it is used.

## 4. Add an API key
Already `.env.example` added in project folder.
Renamed `.env.example` to `.env` in the project folder, beside `requirements.txt`. Add the key for the provider you plan to use:

```dotenv
OPENAI_API_KEY=Enter_your_openai_key_here_without_quotes
GEMINI_API_KEY=Enter_your_gemini_key_here_without_quotes
```

Replace the example values with your own keys. You can include only the key you need. Do not add quotation marks, and do not share or commit your `.env` file. The app defaults to OpenAI; you can select Gemini in the sidebar when its key is set.

## 5. Set up OCR (optional)

Tesseract is only needed for scanned PDFs that have no selectable text. Install Tesseract OCR 5.x, then check it in PowerShell:

```powershell
tesseract --version
```

If PowerShell cannot find `tesseract`, add its executable path to `.env`. The usual path is:

```dotenv
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

Use the path where Tesseract is actually installed on your computer. If you changed the Windows PATH, restart VS Code.

## 6. Run the application

With the virtual environment active, run:

```powershell
python -m streamlit run app\streamlit_app.py
```

Open the local address printed in the terminal, usually <http://localhost:8501>. To stop the app, press **Ctrl+C** in the terminal.

## 7. Upload and index documents

1. Select **OpenAI** or **Gemini** in the sidebar. The selected provider needs its API key in `.env`.
2. Upload PDF, DOCX, or TXT files under **Add documents**.
3. Select **Index documents** and wait for indexing to finish.
4. Ask a question about the indexed documents.

Chroma indexes are stored locally under `vectorstores/chroma/`, with separate indexes for OpenAI and Gemini embeddings. Documents must be indexed for the selected provider before they can be retrieved. The cross-encoder reranker runs on CPU and may take longer the first time while it loads its model.

## Troubleshooting

### `No module named streamlit` (or another package)

Make sure the virtual environment is active, then install the requirements again:

```powershell
python -m pip install -r requirements.txt
```

### The app says an API key is missing

Check that `.env` is beside `requirements.txt`, that the key name is exactly `OPENAI_API_KEY` or `GEMINI_API_KEY`, and that the value has no quotation marks. Restart Streamlit after changing `.env`.

### The app cannot find an answer

Check that the document is indexed for the currently selected provider. The answer depends on content the retriever finds in indexed documents; information not found there may not be returned.

### OCR is not working

Check `tesseract --version` and confirm `TESSERACT_CMD` points to the installed `tesseract.exe`. OCR is used for scanned PDF pages without extractable text.

## Project structure

| Path | Purpose |
|---|---|
| `app/streamlit_app.py` | Streamlit interface and chat sessions |
| `config/config.json` | Default provider, model, chunking, and retrieval settings |
| `data/uploaded_docs/` | Documents uploaded for indexing |
| `modules/loader.py` | Loads PDF, DOCX, and TXT files, with OCR integration |
| `modules/ocr_reader.py` | OCR for scanned PDF pages |
| `modules/splitter.py` | Splits documents into chunks |
| `modules/embedder.py` | Creates embeddings and stores them in ChromaDB |
| `modules/hybrid_retriever.py` | Combines Chroma semantic search and BM25 keyword search |
| `modules/cross_encoder_reranker.py` | Reranks retrieved document chunks |
| `modules/rag_chain.py` | Builds grounded answers and handles follow-up questions |
| `modules/memory.py` | Per-chat LangGraph memory |
| `vectorstores/chroma/` | Local provider-specific indexes, created during indexing |
| `requirements.txt` | Python package dependencies |
| `.env.example` | Sample Environment File.Rename this file to .env at the time of execution |
| `Sample_Input_Documents/` | This folder contains sample input file in .txt,.pdf and .docx format |
| `EmployeeKnowledgeAssistant Demo.mp4` | Application Demo |
| `EmployeeKnowledgeAssistant Technical Walkthrough.pptx` | Technical Presentation |


