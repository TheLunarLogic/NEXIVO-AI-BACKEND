import os
import logging
from typing import AsyncGenerator

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from supabase import create_client, Client

from rag.file_processor import get_vectorstore
from rag.knowledge_retriever import retrieve_and_rerank_knowledge

load_dotenv(".env.local")

logger = logging.getLogger(__name__)

# ── Supabase client ──────────────────────────────────────────────
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")

_supabase: Client | None = None


def _get_supabase() -> Client:
    global _supabase
    if _supabase is None:
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_KEY must be set in .env.local")
        _supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _supabase


# ── LLM ──────────────────────────────────────────────────────────
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3,
    streaming=True,
)

SYSTEM_PROMPT = """You are a helpful AI assistant. Answer questions using the provided context from the knowledge base.

Rules:
1. If relevant context is provided, base your answer on it.
2. If no relevant context is found, say so honestly.
3. Be concise and conversational.
4. Do not make up information that is not in the context."""


# ── Thread management ────────────────────────────────────────────

def start_thread() -> str:
    """Create a new chat thread in Supabase and return its UUID."""
    try:
        sb = _get_supabase()
        
        # Insert a new record into chat_threads. 
        # In supabase-py, .insert({}) might be problematic if the table expects at least one field.
        # We explicitly insert a dummy field or rely on defaults, but let's try with empty dict first as before,
        # but capture the error properly.
        logger.info("Attempting to create a new thread in Supabase...")
        import uuid
        new_id = str(uuid.uuid4())
        result = sb.table("chat_threads").insert({"id": new_id}).execute()
        
        if not result.data:
            raise RuntimeError("Supabase returned empty data on insert.")
            
        thread_id = result.data[0]["id"]
        logger.info(f"Successfully created chat thread: {thread_id}")
        return thread_id
    except Exception as e:
        logger.error(f"Error in start_thread: {e}", exc_info=True)
        raise


def get_thread_messages(thread_id: str) -> list[dict]:
    """Fetch all messages for a thread, ordered by timestamp."""
    sb = _get_supabase()
    result = (
        sb.table("chat_messages")
        .select("id, role, content, timestamp")
        .eq("thread_id", thread_id)
        .order("timestamp", desc=False)
        .execute()
    )
    return result.data


def _store_message(thread_id: str, role: str, content: str) -> None:
    """Insert a single message into chat_messages."""
    sb = _get_supabase()
    sb.table("chat_messages").insert({
        "thread_id": thread_id,
        "role": role,
        "content": content,
    }).execute()


# ── RAG + Streaming chat ─────────────────────────────────────────

def _retrieve_context(question: str) -> str:
    """Retrieve relevant context from the shared knowledge base."""
    vs = get_vectorstore()
    if vs is None:
        return ""

    try:
        count = vs._collection.count()
        if count == 0:
            return ""
    except Exception:
        return ""

    result = retrieve_and_rerank_knowledge(question, vs)

    if isinstance(result, dict):
        return result.get("formatted_context", "")
    return ""


async def stream_chat_response(thread_id: str, user_message: str) -> AsyncGenerator[str, None]:
    """
    Process a user message through RAG pipeline and stream the LLM response.
    Yields SSE-formatted data chunks.
    """
    # 1. Store user message
    _store_message(thread_id, "user", user_message)

    # 2. Retrieve context from knowledge base
    context = _retrieve_context(user_message)

    # 3. Build messages for the LLM
    system_content = SYSTEM_PROMPT
    if context:
        system_content += f"\n\n--- KNOWLEDGE BASE CONTEXT ---\n{context}\n--- END OF CONTEXT ---"
    else:
        system_content += "\n\nNo relevant documents were found in the knowledge base for this query."

    # Load conversation history (last 20 messages for context window)
    history = get_thread_messages(thread_id)
    messages = [SystemMessage(content=system_content)]

    # Add recent conversation history (exclude the message we just stored)
    for msg in history[:-1][-20:]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            from langchain_core.messages import AIMessage
            messages.append(AIMessage(content=msg["content"]))

    messages.append(HumanMessage(content=user_message))

    # 4. Stream the LLM response
    full_response = ""
    try:
        async for chunk in llm.astream(messages):
            token = chunk.content
            if token:
                full_response += token
                yield token
    except Exception as e:
        logger.error(f"LLM streaming error: {e}")
        error_msg = "Sorry, I encountered an error generating a response."
        full_response = error_msg
        yield error_msg

    # 5. Store the complete assistant response
    if full_response:
        _store_message(thread_id, "assistant", full_response)
