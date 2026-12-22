import hashlib
import io
import os
import re
import tempfile
from pathlib import Path

import faiss
import gdown
import numpy as np
import streamlit as st
from docx import Document
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="AI Document Assistant", page_icon="📚", layout="wide")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-120b"
SUPPORTED = {".pdf", ".docx", ".txt", ".md"}
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5


# ---------- 1. Extract text from each supported file type ----------

def extract_pdf(file_bytes, filename):
    """Return one text record per PDF page, preserving its page number."""
    records = []
    reader = PdfReader(io.BytesIO(file_bytes))
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append({"filename": filename, "page": page_number, "text": text})
    return records


def extract_docx(file_bytes, filename):
    """DOCX does not reliably store page boundaries, so page is None."""
    document = Document(io.BytesIO(file_bytes))
    text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
    return [{"filename": filename, "page": None, "text": text}] if text.strip() else []


def extract_text_file(file_bytes, filename):
    """Read TXT and Markdown as UTF-8, with a fallback for other encodings."""
    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1")
    return [{"filename": filename, "page": None, "text": text}] if text.strip() else []


def extract_document(file_bytes, filename):
    """Choose the correct extractor based on the file extension."""
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        return extract_pdf(file_bytes, filename)
    if extension == ".docx":
        return extract_docx(file_bytes, filename)
    if extension in {".txt", ".md"}:
        return extract_text_file(file_bytes, filename)
    raise ValueError(f"Unsupported file type: {extension}")


# ---------- 2. Split extracted text into overlapping chunks ----------

def split_into_chunks(records, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split each page/record separately and copy its source metadata."""
    chunks = []
    step = max(1, chunk_size - overlap)

    for record in records:
        text = re.sub(r"\s+", " ", record["text"]).strip()
        if not text:
            continue

        start = 0
        while start < len(text):
            part = text[start:start + chunk_size].strip()
            if part:
                chunks.append({
                    "filename": record["filename"],
                    "page": record["page"],
                    "text": part,
                })
            if start + chunk_size >= len(text):
                break
            start += step

    return chunks


# ---------- 3. Load the embedding model once ----------

@st.cache_resource(show_spinner="Loading the sentence-transformer model...")
def load_embedding_model():
    return SentenceTransformer(MODEL_NAME)


def make_embeddings(texts):
    model = load_embedding_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype="float32")


# ---------- 4. Build/rebuild FAISS from saved vectors ----------

def rebuild_faiss():
    chunks = st.session_state.chunks
    vectors = st.session_state.embeddings

    if not chunks:
        st.session_state.faiss_index = None
        return

    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)  # cosine similarity because vectors are normalized
    index.add(vectors)
    st.session_state.faiss_index = index


def add_documents(files):
    """Extract and embed only new files; existing document vectors are reused."""
    new_chunks = []
    added_files = 0
    skipped_files = []

    for filename, file_bytes in files:
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        document_id = f"{filename}:{file_hash}"

        if document_id in st.session_state.processed_files:
            skipped_files.append(filename)
            continue

        records = extract_document(file_bytes, filename)
        chunks = split_into_chunks(records)

        if not chunks:
            skipped_files.append(filename)
            continue

        new_chunks.extend(chunks)
        st.session_state.processed_files.add(document_id)
        added_files += 1

    if new_chunks:
        texts = [item["text"] for item in new_chunks]
        new_vectors = make_embeddings(texts)

        if st.session_state.embeddings is None:
            st.session_state.embeddings = new_vectors
        else:
            st.session_state.embeddings = np.vstack(
                [st.session_state.embeddings, new_vectors]
            )

        st.session_state.chunks.extend(new_chunks)
        rebuild_faiss()

    return added_files, skipped_files, len(new_chunks)


# ---------- 5. Hybrid semantic + keyword search ----------

def keyword_scores(question, chunks):
    """Give each chunk a simple score based on meaningful question words."""
    stop_words = {
        "what", "when", "where", "which", "who", "whom", "whose", "why",
        "how", "the", "and", "for", "with", "from", "that", "this", "are",
        "was", "were", "does", "did", "can", "could", "would", "should",
        "tell", "about", "explain", "please", "document", "information",
    }
    words = {
        word.lower() for word in re.findall(r"[a-zA-Z0-9]+", question)
        if len(word) > 2 and word.lower() not in stop_words
    }

    scores = []
    for chunk in chunks:
        text = chunk["text"].lower()
        matches = sum(1 for word in words if word in text)
        scores.append(matches / max(1, len(words)))
    return np.asarray(scores, dtype="float32")


def hybrid_search(question, top_k=TOP_K):
    """Combine FAISS semantic similarity and keyword matching."""
    chunks = st.session_state.chunks
    index = st.session_state.faiss_index

    if not chunks or index is None:
        return []

    query_vector = make_embeddings([question])
    semantic_scores, _ = index.search(query_vector, len(chunks))
    semantic_scores = semantic_scores[0]

    # FAISS returns results in score order. Convert them back to chunk positions.
    semantic_by_position = np.zeros(len(chunks), dtype="float32")
    distances, positions = index.search(query_vector, len(chunks))
    for score, position in zip(distances[0], positions[0]):
        if position >= 0:
            semantic_by_position[position] = score

    keywords = keyword_scores(question, chunks)

    # Both scores are normalized to a comparable 0-1 range.
    low, high = float(semantic_by_position.min()), float(semantic_by_position.max())
    semantic_normalized = (
        (semantic_by_position - low) / (high - low)
        if high > low else np.ones(len(chunks), dtype="float32")
    )
    combined = 0.70 * semantic_normalized + 0.30 * keywords

    best_positions = np.argsort(combined)[::-1][:min(top_k, len(chunks))]
    results = []
    for position in best_positions:
        item = dict(chunks[int(position)])
        item["score"] = float(combined[position])
        results.append(item)
    return results


# ---------- 6. Ask Groq using only retrieved document context ----------

def answer_from_context(question, sources, api_key):
    client = Groq(api_key=api_key)

    context_parts = []
    for number, source in enumerate(sources, start=1):
        page_label = f", page {source['page']}" if source["page"] else ""
        context_parts.append(
            f"[Source {number}: {source['filename']}{page_label}]\n{source['text']}"
        )
    context = "\n\n".join(context_parts)

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.1,
        max_completion_tokens=1200,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an AI document assistant. Answer the user's question "
                    "using only the supplied document context. Do not use outside "
                    "knowledge or make assumptions. If the context does not contain "
                    "the answer, clearly say: 'The provided documents do not contain "
                    "enough information to answer this question.' You may summarize "
                    "or explain the context, but do not invent facts."
                ),
            },
            {
                "role": "user",
                "content": f"DOCUMENT CONTEXT:\n{context}\n\nQUESTION:\n{question}",
            },
        ],
    )
    return response.choices[0].message.content


# ---------- 7. Load files from public Google Drive links ----------

def load_from_drive(drive_url):
    """Download a public Drive file or folder into a temporary directory."""
    temp_dir = tempfile.mkdtemp(prefix="document_assistant_")
    downloaded = []

    if "drive.google.com" not in drive_url and "docs.google.com" not in drive_url:
        raise ValueError("Please paste a Google Drive file or folder link.")

    if "/folders/" in drive_url:
        result = gdown.download_folder(
            url=drive_url,
            output=temp_dir,
            quiet=True,
            use_cookies=False,
        )
        paths = [Path(item) for item in (result or [])]
    else:
        output_path = os.path.join(temp_dir, "drive_download")
        result = gdown.download(
            url=drive_url,
            output=output_path,
            quiet=True,
            fuzzy=True,
            use_cookies=False,
        )
        paths = [Path(result)] if result else []

    for path in paths:
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            downloaded.append((path.name, path.read_bytes()))

    if not downloaded:
        raise ValueError(
            "No supported files were found. Make sure the Drive file/folder is "
            "shared as 'Anyone with the link' and contains PDF, DOCX, TXT, or MD files."
        )
    return downloaded


# ---------- 8. Streamlit interface ----------

def initialize_state():
    defaults = {
        "chunks": [],
        "embeddings": None,
        "faiss_index": None,
        "processed_files": set(),
        "last_sources": [],
        "last_answer": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()

st.title("📚 AI Document Assistant")
st.write(
    "Upload documents or add a public Google Drive link. Ask questions and get "
    "answers grounded in the documents."
)

with st.sidebar:
    st.header("Add documents")
    uploaded_files = st.file_uploader(
        "Choose PDF, DOCX, TXT, or MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Process uploaded files", use_container_width=True):
        if not uploaded_files:
            st.warning("Please select at least one file.")
        else:
            file_items = [(file.name, file.getvalue()) for file in uploaded_files]
            try:
                with st.spinner("Extracting text and creating embeddings..."):
                    added, skipped, count = add_documents(file_items)
                st.success(f"Added {added} file(s) and created {count} new chunk(s).")
                if skipped:
                    st.info("Skipped already processed or empty files: " + ", ".join(skipped))
            except Exception as error:
                st.error(f"Could not process the uploaded files: {error}")

    st.divider()
    st.subheader("Google Drive")
    drive_url = st.text_input("Paste a public Drive file or folder link")
    if st.button("Load from Google Drive", use_container_width=True):
        if not drive_url.strip():
            st.warning("Paste a Google Drive link first.")
        else:
            try:
                with st.spinner("Downloading files from Google Drive..."):
                    drive_files = load_from_drive(drive_url.strip())
                with st.spinner("Extracting text and creating embeddings..."):
                    added, skipped, count = add_documents(drive_files)
                st.success(f"Added {added} file(s) and created {count} new chunk(s).")
                if skipped:
                    st.info("Skipped already processed or empty files: " + ", ".join(skipped))
            except Exception as error:
                st.error(f"Google Drive loading failed: {error}")

    st.divider()
    st.caption("Google Drive files must be accessible to anyone with the link.")

# Document overview
st.subheader("Document information")
if st.session_state.chunks:
    filenames = sorted({chunk["filename"] for chunk in st.session_state.chunks})
    col1, col2 = st.columns(2)
    col1.metric("Documents loaded", len(filenames))
    col2.metric("Chunks created", len(st.session_state.chunks))

    with st.expander("View extracted document text and chunk details"):
        for filename in filenames:
            file_chunks = [
                chunk for chunk in st.session_state.chunks
                if chunk["filename"] == filename
            ]
            st.markdown(f"**{filename}**")
            st.caption(f"{len(file_chunks)} chunk(s)")
            for number, chunk in enumerate(file_chunks, start=1):
                page_text = f" · Page {chunk['page']}" if chunk["page"] else ""
                st.markdown(f"Chunk {number}{page_text}")
                st.write(chunk["text"])
                st.divider()
else:
    st.info("No documents loaded yet. Add a document using the sidebar.")

# Question area
st.subheader("Ask your documents")
question = st.text_area(
    "Your question",
    placeholder="Example: What are the main points in the document?",
    height=100,
)

if st.button("Get answer", type="primary"):
    if not st.session_state.chunks:
        st.warning("Please load and process at least one document first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Searching your documents..."):
                sources = hybrid_search(question.strip())
            if not sources:
                st.warning("No relevant document chunks were found.")
            else:
                try:
                    api_key = st.secrets["GROQ_API_KEY"]
                except Exception:
                    api_key = os.environ.get("GROQ_API_KEY")

                if not api_key:
                    st.error(
                        "Groq API key not found. Add GROQ_API_KEY to "
                        "Streamlit secrets before asking questions."
                    )
                else:
                    with st.spinner("Preparing an answer from the retrieved sources..."):
                        answer = answer_from_context(question.strip(), sources, api_key)
                    st.session_state.last_answer = answer
                    st.session_state.last_sources = sources
        except Exception as error:
            st.error(f"Something went wrong while answering: {error}")

if st.session_state.last_answer:
    st.markdown("### Answer")
    st.write(st.session_state.last_answer)

    st.markdown("### Retrieved sources")
    for number, source in enumerate(st.session_state.last_sources, start=1):
        page_text = f" · Page {source['page']}" if source["page"] else ""
        with st.expander(f"{number}. {source['filename']}{page_text}"):
            st.write(source["text"])
