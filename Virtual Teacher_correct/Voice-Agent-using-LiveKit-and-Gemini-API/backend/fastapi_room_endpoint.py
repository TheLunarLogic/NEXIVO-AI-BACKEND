import os
import logging
# pyrefly: ignore [missing-import]
from livekit import api
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from rag.config import CONFIG
from rag.file_processor import process_file, delete_document, list_documents, clear_all_documents
from chat_handler import start_thread, stream_chat_response, get_thread_messages

load_dotenv(".env.local")

logger = logging.getLogger(__name__)

app = FastAPI()

@app.on_event("startup")
def on_startup():
    from rag.file_processor import clear_all_documents
    clear_all_documents()
    logger.info("Cleared old vectorstore data on startup.")

# Allow CORS for frontend dev server(s)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load from .env.local
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB


# ─── Token endpoint ───────────────────────────────────────────────

@app.get("/token")
def get_token(identity: str = "user", user: str | None = None):
    if user:
        identity = user

    room_name = f"support-{identity}"

    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(identity)
        .with_grants(api.VideoGrants(room=room_name, room_join=True))
        .to_jwt()
    )

    return {"token": token, "room": room_name}


# ─── File upload endpoint ─────────────────────────────────────────

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    # Validate extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")

    # Validate size
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(400, f"File too large. Max size: {MAX_FILE_SIZE // (1024*1024)}MB")

    # Save to temp location
    upload_dir = CONFIG.get("upload_dir", "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, file.filename)

    with open(file_path, "wb") as f:
        f.write(contents)

    try:
        # Clear all previous documents from vector store before processing new one
        clear_all_documents()
        
        doc_meta = process_file(file_path, file.filename)
        return {"status": "success", "document": doc_meta}
    except Exception as e:
        logger.error(f"Error processing file: {e}")
        raise HTTPException(500, f"Error processing file: {str(e)}")
    finally:
        # Clean up temp file
        if os.path.exists(file_path):
            os.remove(file_path)


# ─── Document management endpoints ────────────────────────────────

@app.get("/documents")
def get_documents():
    return {"documents": list_documents()}


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: str):
    success = delete_document(doc_id)
    if not success:
        raise HTTPException(404, "Document not found")
    return {"status": "deleted", "id": doc_id}


# ─── Chat endpoints ──────────────────────────────────────────────

class ChatMessageRequest(BaseModel):
    thread_id: str
    message: str


@app.post("/chat/start-thread")
def chat_start_thread():
    from chat_handler import start_thread
    try:
        thread_id = start_thread()
        return {"thread_id": thread_id}
    except Exception as e:
        logger.error(f"Failed to create chat thread: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to create chat thread")


@app.post("/chat/message")
async def chat_message(req: ChatMessageRequest):
    from chat_handler import stream_chat_response

    try:
        async def event_generator():
            try:
                async for token in stream_chat_response(req.thread_id, req.message):
                    # SSE format: each token as a data line
                    yield f"data: {token}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:
                logger.error(f"Streaming error: {e}", exc_info=True)
                yield f"data: Error: {str(e)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception as e:
        logger.error(f"Failed to process chat message: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to process chat message")


@app.get("/chat/threads/{thread_id}/messages")
def chat_get_messages(thread_id: str):
    messages = get_thread_messages(thread_id)
    return {"messages": messages}


# ─── Search endpoint (used by agent process via HTTP) ─────────────

class SearchRequest(BaseModel):
    question: str


@app.post("/search")
def search_knowledge(req: SearchRequest):
    from rag.file_processor import get_vectorstore
    from rag.knowledge_retriever import retrieve_and_rerank_knowledge

    vs = get_vectorstore()
    if not vs:
        return {"formatted_context": "Knowledge base is not available."}

    try:
        count = vs._collection.count()
        logger.info(f"Search request: '{req.question}' | Vectorstore has {count} vectors")
        if count == 0:
            return {"formatted_context": "No documents have been uploaded yet."}
    except Exception:
        pass

    result = retrieve_and_rerank_knowledge(req.question, vs)
    return result


@app.get("/health")
def health_check():
    return {"status": "ok", "version": "1.0.1"}


# ─── Run ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "fastapi_room_endpoint:app",
        host="0.0.0.0",
        port=8004,
        reload=True,
        reload_excludes=["uploads*", "kb_chroma_db*"],
    )
