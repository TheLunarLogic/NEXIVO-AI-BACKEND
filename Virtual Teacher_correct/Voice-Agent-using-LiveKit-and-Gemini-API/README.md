# AI Voice Assistant — LiveKit + Gemini Realtime + Dynamic RAG

A real-time AI voice assistant built using **LiveKit Agents**, **Google Gemini**, and a **dynamic RAG pipeline** with file upload support.

Users can upload documents (PDF, DOCX, TXT, MD), set a custom system prompt, and have a real-time voice conversation with an AI assistant that answers questions grounded in the uploaded documents.

---

## ✨ Key Features

* **Real-time Voice Conversation:** Sub-200ms audio latency using LiveKit's WebRTC data plane.
* **Dynamic Document Upload:** Upload files at any time — they're instantly chunked, embedded, and searchable.
* **Context-Aware RAG:** Answers are grounded in your uploaded documents using vector search + cross-encoder reranking.
* **Live System Prompt:** Change the assistant's behavior mid-conversation without disconnecting.
* **Dark-Themed UI:** Modern, responsive interface with Voice Call, System Prompt, and Knowledge Base panels.

---

## 🛠️ Technology Stack

* **Real-time Audio:** **LiveKit** (Agents SDK, React SDK)
* **AI Reasoning & STT/TTS:** **Google Gemini** (Realtime API)
* **RAG Pipeline:**
  * **Vector Database:** **ChromaDB**
  * **Embeddings:** `BAAI/bge-small-en-v1.5` (via `HuggingFace/sentence-transformers`)
  * **Re-ranking:** `ms-marco-MiniLM-L-6-v2` (via `cross-encoder`)
* **Backend Server:** **FastAPI**
* **Frontend UI:** **React** (Vite)

---

## 📁 Project Structure

### Backend

```plaintext
backend/
├── rag/
│   ├── config.py                  # RAG configuration (model, chunking, thresholds)
│   ├── embedding_wrapper.py       # Shared HuggingFace embeddings instance
│   ├── file_processor.py          # File upload processing (parse → chunk → embed)
│   ├── knowledge_retriever.py     # Retrieval + reranking pipeline
│   └── cross_encoder_reranker.py  # Cross-encoder reranker
├── data/
│   └── rag_ready_faqs_data.jsonl  # (Legacy) static knowledge base data
├── .env.local                     # Environment variables (API keys)
├── agent.py                       # LiveKit voice agent
├── fastapi_room_endpoint.py       # FastAPI server (token, upload, search, prompt)
└── requirements.txt               # Python dependencies
```

### Frontend

```plaintext
frontend/
├── src/
│   ├── components/
│   │   ├── SimpleVoiceAssistant.jsx  # Voice call UI with visualizer
│   │   ├── SystemPrompt.jsx          # Editable system prompt panel
│   │   └── KnowledgeBase.jsx         # File upload & document management
│   ├── App.jsx                       # Main layout (two-column dark theme)
│   ├── App.css                       # Application styles
│   ├── index.css                     # Global styles & design tokens
│   └── main.jsx                      # Entry point
├── .env                              # Frontend environment (VITE_LIVEKIT_URL)
└── package.json
```

---

## 🚀 Setup & Run

### Prerequisites

* Python 3.10+
* Node.js 18+
* LiveKit Cloud account (or self-hosted LiveKit server)
* Google Gemini API key

### Backend Setup

```bash
cd backend
pip install -r requirements.txt
```

Create `.env.local`:
```env
LIVEKIT_API_KEY=your_key
LIVEKIT_API_SECRET=your_secret
LIVEKIT_URL=wss://your-project.livekit.cloud
GOOGLE_API_KEY=your_gemini_key
```

### Frontend Setup

```bash
cd frontend
npm install
```

Create `.env`:
```env
VITE_LIVEKIT_URL=wss://your-project.livekit.cloud
```

### Run (3 terminals)

```bash
# Terminal 1: FastAPI server (start FIRST)
cd backend
python fastapi_room_endpoint.py

# Terminal 2: LiveKit agent
cd backend
python agent.py start

# Terminal 3: Frontend dev server
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/token?user=name` | Get LiveKit room token |
| POST | `/upload` | Upload a document (PDF/DOCX/TXT/MD) |
| GET | `/documents` | List uploaded documents |
| DELETE | `/documents/{id}` | Delete a document |
| GET | `/system-prompt` | Get current system prompt |
| POST | `/system-prompt` | Update system prompt |
| POST | `/search` | Search knowledge base (used by agent) |

---

## 🔍 How It Works

1. **Upload:** User uploads a document via the UI → FastAPI server parses, chunks, and embeds it into ChromaDB.
2. **Voice Call:** User connects via LiveKit → Gemini handles real-time STT/TTS.
3. **RAG Search:** When the user asks a question, the agent calls `/search` on the FastAPI server → vector search + cross-encoder reranking → returns relevant context.
4. **Grounded Answer:** The agent answers strictly based on the retrieved context and the current system prompt.
5. **Live Prompt:** System prompt can be changed mid-conversation — the agent picks up the latest prompt on every question.
