import os
import shutil
import uuid
import logging
from datetime import datetime
from typing import Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from rag.embedding_wrapper import embeddings
from rag.config import CONFIG

logger = logging.getLogger(__name__)

# --- In-memory document registry ---
_documents: dict[str, dict] = {}

# --- Shared vectorstore (created on first use) ---
_vectorstore: Optional[Chroma] = None


def _get_or_create_vectorstore() -> Chroma:
    """Get or create the shared Chroma vectorstore. Auto-recovers from dimension mismatches."""
    global _vectorstore
    if _vectorstore is None:
        import chromadb
        chromadb.config.Settings(anonymized_telemetry=False)

        persist_dir = CONFIG["kb_vectorstore_path"]

        # Try to open existing vectorstore; if dimension mismatch, wipe and recreate
        if os.path.exists(persist_dir):
            try:
                vs = Chroma(
                    persist_directory=persist_dir,
                    embedding_function=embeddings,
                    collection_metadata={"hnsw:space": "cosine"},
                )
                # Test with a quick embed to verify dimensions match
                vs.similarity_search("test", k=1)
                _vectorstore = vs
                logger.info(f"Loaded existing Chroma vectorstore at: {persist_dir}")
                return _vectorstore
            except Exception as e:
                logger.warning(f"Stale vectorstore detected ({e}). Deleting and recreating...")
                try:
                    shutil.rmtree(persist_dir)
                except Exception as rm_err:
                    logger.error(f"Could not delete stale vectorstore: {rm_err}")

        _vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Created fresh Chroma vectorstore at: {persist_dir}")
    return _vectorstore


def get_vectorstore() -> Optional[Chroma]:
    """Public accessor for the shared vectorstore."""
    return _get_or_create_vectorstore()


def _extract_text(file_path: str, filename: str) -> str:
    """Extract text from a file based on its extension."""
    ext = os.path.splitext(filename)[1].lower()

    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return text

    elif ext == ".docx":
        import docx
        doc = docx.Document(file_path)
        text = "\n".join(para.text for para in doc.paragraphs)
        return text

    elif ext in (".txt", ".md"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    else:
        raise ValueError(f"Unsupported file type: {ext}")


def process_file(file_path: str, filename: str) -> dict:
    """
    Process an uploaded file: extract text, chunk, embed, and store in vectorstore.
    Returns document metadata dict.
    """
    doc_id = str(uuid.uuid4())[:8]
    logger.info(f"Processing file '{filename}' (id={doc_id})")

    # 1. Extract text
    raw_text = _extract_text(file_path, filename)
    if not raw_text.strip():
        raise ValueError("File contains no extractable text.")

    # 2. Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG.get("chunk_size", 500),
        chunk_overlap=CONFIG.get("chunk_overlap", 50),
    )
    chunks = splitter.split_text(raw_text)
    logger.info(f"Split '{filename}' into {len(chunks)} chunks")

    # 3. Create LangChain Documents with metadata
    docs = [
        Document(
            page_content=chunk,
            metadata={
                "doc_id": doc_id,
                "source_file": filename,
            },
        )
        for chunk in chunks
    ]

    # 4. Add to vectorstore
    vs = _get_or_create_vectorstore()
    vs.add_documents(docs)
    logger.info(f"Added {len(docs)} chunks to vectorstore for '{filename}'")

    # 5. Register in memory
    doc_meta = {
        "id": doc_id,
        "filename": filename,
        "chunk_count": len(chunks),
        "upload_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    _documents[doc_id] = doc_meta

    return doc_meta


def delete_document(doc_id: str) -> bool:
    """Delete a document and all its chunks from the vectorstore."""
    if doc_id not in _documents:
        return False

    vs = _get_or_create_vectorstore()
    # Get all chunk IDs for this document
    results = vs.get(where={"doc_id": doc_id})
    if results and results["ids"]:
        vs.delete(ids=results["ids"])
        logger.info(f"Deleted {len(results['ids'])} chunks for doc_id={doc_id}")

    del _documents[doc_id]
    return True


def clear_all_documents() -> None:
    """Clear all documents from the vector store and registry."""
    global _documents, _vectorstore
    _documents.clear()
    
    vs = _get_or_create_vectorstore()
    try:
        vs.delete_collection()
        logger.info("Deleted Chroma collection.")
    except Exception as e:
        logger.error(f"Error clearing vectorstore: {e}")
    
    # Reset vectorstore so a fresh one is created next time
    _vectorstore = None

def list_documents() -> list[dict]:
    """Return list of all uploaded documents."""
    return list(_documents.values())
