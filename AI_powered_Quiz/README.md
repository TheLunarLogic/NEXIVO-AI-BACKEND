# AI Powered Quiz Generator

A production-ready FastAPI backend that generates high-quality quizzes from **PDF files** or **topics** using AWS Bedrock (LiteLLM), LangChain, and LangGraph.

## 🚀 Key Features
- **PDF Extraction**: Validates and extracts text from digitally-typed PDFs.
- **Topic Expansion**: Uses AWS Bedrock to turn a short topic into comprehensive educational content.
- **Semantic Deduplication**: Uses Amazon Titan Embeddings to remove near-duplicate content chunks.
- **Structured Quiz Generation**: Generates JSON-formatted quizzes with questions, options, correct answers, and explanations.
- **LangGraph Workflow**: Uses a stateful graph to orchestrate the multi-step pipeline with robust error handling.

## 🛠️ Tech Stack
- **FastAPI**: High-performance web framework.
- **AWS Bedrock**: Foundation models (via LiteLLM) for text generation and embeddings.
- **LangGraph**: Orchestrates the multi-node generation pipeline.
- **PyMuPDF**: Robust PDF text extraction.
- **NumPy**: Vector similarity calculations.

## 📐 Architecture
The system uses a directed acyclic graph (DAG) to process inputs:

```text
[Input] → [PDF Validation] → [Content Processing] → [Embeddings/Dedup] → [Quiz Generation] → [JSON Validation] → [Output]
```

| Step | Detail |
| :--- | :--- |
| **Input** | Accepts `multipart/form-data` (PDF) or `application/json` (Topic) |
| **Content** | PDF → extract + chunk │ Topic → Bedrock expansion |
| **Embedding**| Amazon Titan Embed v2 + deduplication |
| **Quiz** | Bedrock (e.g., Google Gemma 3 via Bedrock) generates structured quiz |
| **Validation**| Ensures JSON schema compliance and logic consistency |

## 📦 Installation & Setup

### 1. Prerequisites
- Python 3.10+
- AWS Credentials with Bedrock access (configured in root `.env`)

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Configuration
Ensure your root-level `.env` contains:
```env
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_REGION=us-east-1
```

## 🚥 API Endpoints

### Generate Quiz
`POST /api/generate-quiz`

**Parameters:**
- `file`: (Optional) PDF binary.
- `topic`: (Optional) Topic string.
- `num_questions`: (Default: 5) Number of questions.
- `difficulty`: (Default: "mixed") "easy", "medium", "hard", or "mixed".

**Response:**
```json
{
  "quiz": [
    {
      "question": "What is the capital of France?",
      "options": ["London", "Berlin", "Paris", "Madrid"],
      "answer": "Paris",
      "explanation": "Paris is the capital and largest city of France.",
      "difficulty": "easy"
    }
  ]
}
```

## 📂 Project Structure
```text
AI_powered_quiz/
├── app/
│   ├── core/
│   │   ├── config.py            # Global settings
│   │   └── logging.py           # Structured logging
│   ├── routes/
│   │   └── quiz.py              # Quiz generation endpoint
│   ├── services/
│   │   ├── llm_service.py       # Bedrock LLM integration
│   │   ├── embedding_service.py # Bedrock Embedding integration
│   │   ├── pdf_service.py       # PDF processing
│   │   ├── quiz_service.py      # Output validation/cleaning
│   │   └── langgraph_flow.py    # Pipeline orchestration
│   └── main.py                  # App entry point
├── .env                         # Local overrides
└── requirements.txt
```

## ⚙️ Configuration
Key settings in `app/core/config.py`:
- `LLM_TIMEOUT`: 90s (Handles large generation tasks)
- `SIMILARITY_THRESHOLD`: 0.92 (Threshold for near-duplicate removal)
- `CHUNK_SIZE`: 1000 chars

## 📝 License
Proprietary — NEXIVO-AI.
