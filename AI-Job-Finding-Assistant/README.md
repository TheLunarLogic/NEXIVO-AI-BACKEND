# Job Finding AI Assistant — Backend API

A production-ready AI-powered job search backend built with FastAPI, LangGraph, and Google Gemini. It combines a conversational AI chatbot with a semantic resume-matching pipeline that pulls live job listings from multiple external APIs.

## Features

- **Conversational AI Chat** — Powered by LangGraph + `gemini-2.5-flash` for natural, stateful conversations via REST API
- **Resume-Based Semantic Matching** — Upload a PDF, DOCX, or TXT resume; jobs are ranked by cosine similarity using `all-MiniLM-L6-v2` embeddings
- **Multi-Source Job Aggregation** — Adzuna API + RSS feeds (RemoteOK, Arbeitnow) + JSearch (RapidAPI)
- **Pure Cosine Ranking** — No keyword pre-filtering, no hard thresholds; all jobs ranked by embedding similarity, top 20 returned
- **Clean Deduplication** — Cross-source deduplication by normalised `title + company`
- **Intent Detection** — Chatbot auto-detects job-search intent and routes users to the job finder

## Project Structure

```
AI-Job-Finding-Assistant/
├── backend.py                   # FastAPI server — all API endpoints + LangGraph chatbot
├── resume_pipeline.py           # Resume text extraction (PDF / DOCX / TXT)
├── requirements.txt
├── .env
├── job_fetchers/
│   ├── adzuna.py                # Adzuna job search API
│   ├── jsearch_rapidapi.py      # JSearch via RapidAPI (paginated)
│   ├── rss_fetcher.py           # RSS feeds (RemoteOK, Arbeitnow, ...)
│   └── __init__.py
└── utils/
    ├── embeddings.py            # SentenceTransformer embedding helpers
    ├── query_builder.py         # Structured boolean query builder
    ├── text_processing.py       # HTML cleaning, key-info extraction
    ├── company_info.py          # Company info enrichment
    ├── job_analyzer.py          # Salary / requirements / benefits parser
    ├── resume_validator.py      # Resume validation
    └── role_parser.py           # Role keyword parsing utilities
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `sentence-transformers` requires PyTorch. The first run downloads the `all-MiniLM-L6-v2` model (~80 MB) automatically.

### 2. Environment Variables

Create a `.env` file in the project root:

```env
# Required -- Google Gemini (chatbot LLM)
GOOGLE_API_KEY=your_gemini_api_key_here

# Required for JSearch source
RAPIDAPI_KEY=your_rapidapi_key_here

# Adzuna job search API
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_API_KEY=your_adzuna_api_key

# Optional
PORT=8000
```

### 3. Get API Keys

#### Google Gemini
1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Create an API key and set it as `GOOGLE_API_KEY`

#### RapidAPI (JSearch)
1. Sign up at [RapidAPI Hub](https://rapidapi.com/hub)
2. Subscribe to **JSearch** -- `jsearch.p.rapidapi.com` (free tier available)
3. Set the key as `RAPIDAPI_KEY`

#### Adzuna
Register at [developer.adzuna.com](https://developer.adzuna.com/) and set `ADZUNA_APP_ID` and `ADZUNA_API_KEY`.

#### RSS Feeds
Free and public -- no key required (RemoteOK, Arbeitnow).

## Running

```bash
python backend.py
```

Server starts at `http://localhost:8000`. Interactive API docs at `http://localhost:8000/docs`.

## API Endpoints

### Health

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `GET` | `/health` | Health check |

### Chat

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Send a chat message |
| `GET` | `/chat/history/{thread_id}` | Get conversation history |

**POST /chat** — Request body:
```json
{
  "message": "Hello, help me find a job",
  "thread_id": "optional-uuid-for-conversation"
}
```

**Response:**
```json
{
  "reply": "Sure! Please use the /find_jobs endpoint with your resume file.",
  "thread_id": "generated-or-provided-uuid"
}
```

### Job Finder

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/find_jobs` | Find jobs matching a resume |

**POST /find_jobs** — Multipart form:
- `resume` (file, required): PDF, DOCX, or TXT resume
- `role` (string, optional): Desired job role
- `location` (string, optional): Job location
- `experience_level` (string, optional): Entry/Mid/Senior/Executive
- `stream` (string, optional): `"true"` for SSE streaming, `"false"` (default) for batch JSON

## How the Pipeline Works

```
Resume Upload → Text Extraction → Embed Resume
                                      |
              Parallel Job Fetch ←────┘
              ├── JSearch RapidAPI (30 × 2 pages)
              ├── RSS feeds (30 jobs)
              └── Adzuna (20 jobs)
                      |
              Deduplication (title + company + link)
                      |
              Embed Job Descriptions (batch cap: 100)
                      |
              Cosine Similarity vs Resume
                      |
              Sort & Return Top 20
                      |
              Enrich: company info, salary, requirements, benefits
```

## Adding a New Job Source

1. Create `job_fetchers/my_source.py`:

```python
def fetch_my_source_jobs(role=None, location=None, max_results=20):
    # Return list of dicts: title, company, location, description, link, source
    ...
```

2. In `backend.py`, add it inside `/find_jobs` (wrap in `try/except`).

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Backend won't start | Check `GOOGLE_API_KEY` is set |
| 0 jobs returned | Verify `RAPIDAPI_KEY` and Adzuna credentials |
| Slow first run | `all-MiniLM-L6-v2` downloads ~80 MB on first use |
| Resume upload fails | Supported: PDF, DOCX, TXT (max ~5 MB) |

## Key Dependencies

| Package | Purpose |
|---------|---------|
| `fastapi` + `uvicorn` | REST API backend |
| `langgraph` + `langchain-google-genai` | LLM chatbot |
| `sentence-transformers` | Resume + job embeddings (local, free) |
| `scikit-learn` | Cosine similarity calculation |
| `feedparser` | RSS feed parsing |
| `beautifulsoup4` | HTML description cleaning |
| `PyPDF2` + `python-docx` | Resume parsing |

## License

Open source -- free to use, modify, and distribute.
