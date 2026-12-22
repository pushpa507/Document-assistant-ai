# AI Document Assistant

A beginner-friendly Streamlit app that reads PDF, DOCX, TXT, and Markdown files, creates searchable text chunks, and answers questions using Groq.

## Features

- Upload PDF, DOCX, TXT, and MD files.
- Load public Google Drive files or folders containing those formats.
- Extract text while preserving PDF page numbers.
- Split text into overlapping chunks and retain filename/page metadata.
- Create Sentence Transformers embeddings once for each newly added file.
- Store chunks, vectors, and processed-file fingerprints in Streamlit session state.
- Search with FAISS semantic similarity and simple keyword matching.
- Ask questions using Groq; answers are instructed to use only retrieved document context.
- Show retrieved source chunks below each answer.

## Requirements

Use Python 3.11 or 3.12. The packages and version ranges are listed in `requirements.txt`.

## 1. Create a project folder

Put these files in one folder:

- `app.py`
- `requirements.txt`
- `README.md`

## 2. Create and activate a virtual environment (recommended)

Windows:

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
```

macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

## 3. Install packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` embedding model. This may take a few minutes and requires an internet connection.

## 4. Add your Groq API key using Streamlit secrets

Create a folder named `.streamlit` in the project folder. Inside it, create a file named `secrets.toml`:

```toml
GROQ_API_KEY = "paste-your-own-key-here"
```

Do not share this file or upload it to GitHub. Add `.streamlit/secrets.toml` to `.gitignore` if you use Git.

The app reads the key from `st.secrets["GROQ_API_KEY"]`. It never contains a hardcoded key.

## 5. Run the app

```bash
streamlit run app.py
```

## 6. Google Drive notes

- The Drive file or folder must be shared with **Anyone with the link – Viewer**.
- Supported formats are PDF, DOCX, TXT, and MD.
- Google Docs/Sheets native documents are not converted by this simple version; export them to a supported file type first.
- Large folders may take time to download. Only supported files are added to the app.

## How it works

1. **Extract:** Each file type has its own extraction function. PDF text is recorded page by page. DOCX, TXT, and MD do not have reliable page metadata, so their page value is shown as unavailable.
2. **Chunk:** Each extracted text record is split into overlapping 900-character chunks, with a 150-character overlap.
3. **Embed:** Sentence Transformers converts each new chunk into a vector. Existing files are identified by filename and file-content hash, so the app skips embedding them again during the same session.
4. **Index:** FAISS stores the normalized vectors and performs semantic search.
5. **Hybrid search:** Semantic similarity is combined with keyword matching to rank the most relevant chunks.
6. **Answer:** The retrieved chunks are sent to Groq as the only document context. The answer is followed by the retrieved source text.

## Important limitations

- The current version stores documents, vectors, and the FAISS index in Streamlit session state. They are reused during the current browser session, but are not a permanent database. Restarting the app or starting a new session means documents need to be loaded again.
- This is a simple document Q&A helper, not a guarantee that every answer is correct. Check the displayed source passages.
- Scanned/image-only PDFs may need OCR. This version extracts selectable PDF text and does not include OCR.
- PDF page numbers are preserved. DOCX/TXT/MD page numbers are not available from their file formats in this implementation.
- A public Drive link is required; private Drive files and folders are not supported in this version.

## Troubleshooting

- **Groq key error:** Check that `.streamlit/secrets.toml` exists and the key is spelled exactly `GROQ_API_KEY`.
- **Drive download error:** Check the link permissions and confirm it is a file/folder link from Google Drive.
- **FAISS installation issue:** Use Python 3.11 or 3.12 and install from `requirements.txt`.
- **Model download issue:** Check your internet connection, then rerun the app.
