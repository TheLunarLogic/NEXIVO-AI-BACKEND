from functools import lru_cache
from typing import Literal

from langchain_community.embeddings import HuggingFaceEmbeddings


MODEL_NAME = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Create the shared HuggingFace embeddings instance on first use."""
    try:
        return HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace embeddings could not be initialized. "
            "Install the backend requirements with a compatible tokenizers version "
            "(see backend/requirements.txt)."
        ) from exc


from langchain_core.embeddings import Embeddings

class LazyEmbeddings(Embeddings):
    """Proxy that delays model loading until embeddings are actually used."""

    def _resolve(self) -> HuggingFaceEmbeddings:
        return get_embeddings()

    def __getattr__(self, name: str):
        return getattr(self._resolve(), name)

    def embed_query(self, text: str):
        return self._resolve().embed_query(text)

    def embed_documents(self, texts):
        return self._resolve().embed_documents(texts)


# --- Shared HuggingFace Embeddings Instance ---
embeddings = LazyEmbeddings()


INSTRUCTION_TUNED_MODELS = {
    # Add other instruction-tuned models here if needed
    "bge-small-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "Represent this document for retrieval: "
    },
    "bge-large-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "Represent this document for retrieval: "
    },
    "e5-base-v2": {
        "query_prefix": "query: ",
        "doc_prefix": "passage: "
    },
    "e5-large-v2": {
        "query_prefix": "query: ",
        "doc_prefix": "passage: "
    },
    "mxbai-embed-large": {
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "Represent this document for retrieval: "
    }
}

def prepare_text_for_embedding(
    text: str,
    mode: Literal["query", "doc"],
    model_name: str
) -> str:
    """
    Prepares text for embedding based on whether the embedding model is instruction-tuned.
    
    Args:
        text (str): The raw text to embed.
        mode (str): "query" for user queries, "doc" for KB/document chunks.
        model_name (str): The name of the embedding model (e.g., 'BAAI/bge-small-en-v1.5').
    
    Returns:
        str: The processed text with prefixes if required.
    """
    model_key = model_name.split("/")[-1]  # Strip repo owner if exists

    if model_key in INSTRUCTION_TUNED_MODELS:
        prefixes = INSTRUCTION_TUNED_MODELS[model_key]
        prefix = prefixes["query_prefix"] if mode == "query" else prefixes["doc_prefix"]
        return f"{prefix}{text.strip()}"
    
    # Default: return raw text
    return text.strip()


if __name__ == "__main__":
    # Test query
    query_text = "What is a vector database?"
    prepared_query = prepare_text_for_embedding(query_text, mode="query", model_name="BAAI/bge-small-en-v1.5")
    print("Query prepared:\n", prepared_query)

    # Test document chunk
    doc_text = "ChromaDB is a vector database for AI applications."
    prepared_doc = prepare_text_for_embedding(doc_text, mode="doc", model_name="BAAI/bge-small-en-v1.5")
    print("Doc prepared:\n", prepared_doc)

    # Test embeddings instance
    test_embedding = get_embeddings().embed_query("Hello world")
    print(f"\nEmbedding dimension: {len(test_embedding)}")
    print(f"First 5 values: {test_embedding[:5]}")
