import os
import json
import logging
from langchain_community.document_transformers import EmbeddingsRedundantFilter
from langchain_core.documents import Document
from typing import List

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rag.config import CONFIG
from rag.embedding_wrapper import embeddings
from dotenv import load_dotenv
from rag.cross_encoder_reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)
load_dotenv()

# --- INITIALIZATION ---
reranker = CrossEncoderReranker()


def retrieve_relevant_documents(
    question: str,
    vectorstore,
    k_value,
    filter,
    relevance_threshold = CONFIG["rag_chain"]["retriever_common"].get("relevance_threshold", 0.7),
    type_of_docs = "article"
) -> List[Document]:
    
    """
    Retrieves and filters candidate documents from the single vector store.
    """
    try:
        search_kwargs = {"k": k_value}
        if filter:
            search_kwargs["filter"] = filter
        results = vectorstore.similarity_search_with_score(
            question, 
            **search_kwargs
        )
    except Exception as e:
        logger.error(f"Error retrieving from vectorstore: {e}")
        return {"answer": "I encountered an error while searching my knowledge base.", "references": ""}

    logger.info(f"Retrieved {len(results)} results. Scores: {[f'{s:.4f}' for _, s in results]}")

    candidate_docs = []
    for doc, score in results:
        if score < relevance_threshold: 
            doc.metadata["similarity_score"] = score
            candidate_docs.append(doc)
    
    logger.info(f"After threshold filter ({relevance_threshold}): {len(candidate_docs)} docs remain")

    if not candidate_docs:
        logger.warning("No documents passed the relevance threshold.")
        return {"answer": "I couldn't find any relevant information for that topic.", "references": ""}
    return candidate_docs


# --- RETRIEVAL ENGINE ---
def retrieve_and_rerank_knowledge(
    question: str,
    vectorstore,
    key_value = CONFIG["rag_chain"]["retriever_knowledge"].get("k_initial", 10),
    filter = None,
    relevance_threshold = CONFIG["rag_chain"]["retriever_common"].get("relevance_threshold", 0.7),
    use_cross_encoder=CONFIG["rag_chain"]["retriever_common"]["enable_cross_encoder"],
    use_redundant_filter=CONFIG["rag_chain"]["retriever_common"]["enable_redundancy_filter"]
):
    """
    Core retrieval function: Fetches, reranks, and formats context.
    """
    logger.info(f"Core Knowledge Retrieval for: '{question}'")
    
    # 1. RETRIEVE
    candidate_docs = retrieve_relevant_documents(question, vectorstore, key_value, filter, relevance_threshold)
    if isinstance(candidate_docs, dict):
        return candidate_docs  # Return error/empty dict
    if not candidate_docs:
        return {"formatted_context": "No documents found after initial retrieval."}

    # 2. RERANK
    if use_cross_encoder:
        logger.info("Applying Cross-Encoder reranking...")
        top_n_for_cross_encoder = CONFIG["rag_chain"]["retriever_common"]["top_n_before_cross_encoder"]
        reranked_docs = reranker.rerank(question, candidate_docs[:top_n_for_cross_encoder])
    else:
        reranked_docs = sorted(candidate_docs, key=lambda x: x.metadata["similarity_score"])

    if not reranked_docs:
        return {"formatted_context": "No documents found after reranking."}

    # 3. FILTER REDUNDANT
    max_docs_to_llm = CONFIG["rag_chain"]["retriever_knowledge"].get("max_docs_to_llm", 3)
    top_docs_before_filter = reranked_docs[:max_docs_to_llm]

    if use_redundant_filter:
        redundancy_threshold = CONFIG["rag_chain"]["retriever_common"]["redundancy_threshold"]
        redundant_filter = EmbeddingsRedundantFilter(embeddings=embeddings._resolve(), similarity_threshold=redundancy_threshold)
        top_docs = redundant_filter.transform_documents(top_docs_before_filter)
    else:
        top_docs = top_docs_before_filter

    if not top_docs:
        return {"formatted_context": "All relevant docs were filtered as redundant."}

    # 4. GATHER CONTEXT FROM ALL TOP DOCS
    context_parts = []
    for doc in top_docs:
        if isinstance(doc, tuple):
            doc = doc[0]
        if isinstance(doc, Document):
            context_parts.append(doc.page_content)

    if not context_parts:
        return {"formatted_context": "No document content could be extracted."}

    formatted_context = "\n\n---\n\n".join(context_parts)
    
    logger.info(f"Returning context from {len(context_parts)} chunks ({len(formatted_context)} chars)")

    return {
        "formatted_context": formatted_context,
        "references": "",
        "youtube_tutorials": "",
    }


if __name__ == "__main__":
    import logging
    from rag.file_processor import get_vectorstore

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    
    logger = logging.getLogger(__name__)

    vectorstore = get_vectorstore()
    if not vectorstore:
        logger.error("Vectorstore could not be loaded or created.")
        exit(1)
    
    logger.info(f"Vectorstore loaded: {type(vectorstore)}")

    sample_question = "What is AI Server?"
    result = retrieve_and_rerank_knowledge(sample_question, vectorstore)

    if isinstance(result, dict):
        logger.info("Retrieved result keys: " + ", ".join(result.keys()))
        for k, v in result.items():
            print(f"\n{k}:\n{v}")
    else:
        logger.warning("Unexpected result type: %s", type(result))

