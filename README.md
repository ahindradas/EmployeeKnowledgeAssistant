# Employee Knowledge Assistant


## 1. Prerequisite
1. Python 3.11, 64-bit and Add Python to PATH
2. Visual Studio Code, current stable version. 
3. Tesseract OCR 5.x is optional.


## 2. Open the project in VS Code
1. Extract the **EmployeeKnowledgeAssistant.zip** somewhere you can write to, such as `C:\Users\YourName\Documents\EmployeeKnowledgeAssistant`.
2. In VS Code, choose **File → Open Folder** and select the folder `C:\Users\YourName\Documents\EmployeeKnowledgeAssistant`
3. Open **Terminal → New Terminal**. The terminal should start in that project folder.
4. Confirm the folder is correct:
    You should see `app`, `config`, `data`,`modules`,`vectorstores`, `requirements.txt`, and `README.md`.

## 3. Create a virtual environment and install packages

The shared project does not include a virtual environment. Create one on your computer:
py -3.11 -m venv .myenv

Run this follwing command in powershell:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

Activate Virtual Environment:
.\.venv\Scripts\Activate.ps1

Install the packages:
python -m pip install --upgrade pip
pip install -r requirements.txt


The requirements file installs Streamlit, LangChain, LangGraph, ChromaDB, BM25, sentence-transformers, document readers, and OCR Python packages. The first installation can take several minutes .

## 4. Create your `.env` file and add an API key
The shared project does not include an `.env` file. Create one in the same folder as `requirements.txt`:

add the text below:
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
 

Save the file as `.env` in the project folder. Do not add quotes around the key . The app defaults to OpenAI (`llm_provider` in `config/config.json`); you can select Gemini in the sidebar if its key is configured.

## 5. configure Tesseract for scanned PDFs

Normal text PDFs do not require Tesseract. For scanned PDFs, install Tesseract OCR 5.x, then verify it from powershell:

tesseract --version

If PowerShell cannot find it, add the full executable path to `.env`. Typical installer path:
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe

If your Tesseract installation is in another folder, use that folder’s `tesseract.exe` path instead. Restart VS Code after changing PATH.

## 6. Run the application

In the VS Code powershell terminal, from the project folder, run:

python -m streamlit run app\streamlit_app.py


Streamlit will print a local address, usually `http://localhost:8501`, and may open it in your browser. 

## 7. Add and index documents

1. Select the provider in the sidebar. The selected provider needs its API key in `.env`.
2. Upload PDF, DOCX, or TXT files using **Add documents**.
3. Click **Index documents** and wait for indexing to finish.
4. Ask a question that the uploaded documents answer. 

The app stores Chroma indexes locally under `vectorstores/chroma/`, separately for OpenAI and Gemini embeddings. If you switch providers, index your documents for that provider too. A file must be indexed before it can be used for answers.

The cross-encoder reranker downloads its model the first time it runs and uses the local cache afterward. It can run on CPU; the first question may take longer while the model initializes.

## Common Issue Can Be Arised During Execution

### `No module named streamlit` or another package

Install packages using the project environment’s Python:

python -m pip install -r requirements.txt


### The API key message appears

Check that `.env` is in the project folder beside `requirements.txt`, the key name is spelled exactly (`OPENAI_API_KEY` or `GEMINI_API_KEY`), and there are no quote marks around the value. Restart Streamlit after editing `.env`.

### The app says it cannot find an answer

Confirm the document is listed as indexed for the currently selected provider. Upload and index it if needed. The answer is limited to content the retriever can find in indexed documents. As instructed Answers are grounded and no small talk is included.

### OCR is not working

Check `tesseract --version` and verify `TESSERACT_CMD` points to the actual `tesseract.exe`. OCR is only used when a PDF page has no extractable text.

## Project folders

app/streamlit_app.py                 Streamlit interface and chat sessions
config/config.json                   Default provider, models, chunk and retrieval settings
data/uploaded_docs/                  Local documents uploaded for indexing
modules/loader.py                    PDF, DOCX, TXT loading and OCR integration
modules/ocr_reader.py                OCR for scanned PDF pages
modules/splitter.py                  Document chunking
modules/embedder.py                  Provider embeddings and local ChromaDB
modules/hybrid_retriever.py          Chroma semantic search + BM25 retrieval
modules/cross_encoder_reranker.py    Cross-encoder reranking
modules/rag_chain.py                 Grounded answer generation and follow-up handling
modules/memory.py                    Per-chat LangGraph memory
vectorstores/chroma/                 Local provider-specific indexes, created at runtime
requirements.txt                     Python package dependencies


