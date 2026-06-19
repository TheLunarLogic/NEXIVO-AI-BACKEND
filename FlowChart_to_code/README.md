# Flowchart-to-Code (NEXIVO-AI)

FastAPI backend that converts visual flowchart graphs into runnable, idiomatic source code using LiteLLM → AWS Bedrock.

## Features

- Validate and serialize flowchart graphs (nodes + edges).
- Call an LLM to generate three structured outputs: `code`, `explanation`, and `dryRun`.
- Built-in fallback generator if the LLM call fails.
- CORS configured for a frontend origin via environment variable.

## Repository structure

- `main.py` — FastAPI application entrypoint (runs with Uvicorn).
- `routers/generate_code.py` — POST `/generate-code` route, input validation and LLM orchestration.
- `models/flow_schemas.py` — Pydantic request/response schemas.
- `services/graph_serializer.py` — Graph validation & serialization logic.
- `services/llm_service.py` — Builds prompts, calls LiteLLM/AWS Bedrock, parses responses and provides a fallback.
- `requirements.txt` — Python dependencies.

## Requirements

- Python 3.10+
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment variables

Create a `.env` file at the project root or set these in your environment:

- `AWS_ACCESS_KEY_ID` — AWS access key for Bedrock (optional for local testing if using fallback).
- `AWS_SECRET_ACCESS_KEY` — AWS secret key for Bedrock.
- `AWS_REGION` — AWS region (default: `us-east-1`).
- `BEDROCK_MODEL_ID` — Optional model id override (defaults to a working model in `services/llm_service.py`).
- `FRONTEND_ORIGIN` — Frontend origin allowed for CORS (default: `http://localhost:5173`).

## Running

You can run the service directly (development mode):

```bash
python main.py
```

Or run with `uvicorn`:

```bash
uvicorn main:app --host 0.0.0.0 --port 8005 --reload
```

The app listens on port `8005` by default and exposes a health endpoint at:

```
GET /health
```

## API

### POST /generate-code

Converts a flowchart graph into generated `code`, a plain-English `explanation`, and a `dryRun` simulation.

- URL: `/generate-code`
- Method: `POST`
- Request model: `GenerateCodeRequest` (see `models/flow_schemas.py`)

Example request payload:

```json
{
  "nodes": [
    {"id":"n1","type":"start","data":{}},
    {"id":"n2","type":"input","data":{"variable":"x"}},
    {"id":"n3","type":"process","data":{"expression":"y = x * 2"}},
    {"id":"n4","type":"output","data":{"value":"y"}},
    {"id":"n5","type":"end","data":{}}
  ],
  "edges": [
    {"source":"n1","target":"n2"},
    {"source":"n2","target":"n3"},
    {"source":"n3","target":"n4"},
    {"source":"n4","target":"n5"}
  ],
  "language": "python"
}
```

Example `curl` (JSON):

```bash
curl -X POST http://localhost:8005/generate-code \
  -H "Content-Type: application/json" \
  -d '@payload.json'
```

Responses:

- `200` — JSON with `code`, `explanation`, and `dryRun` fields.
- `422` — Validation error (invalid nodes/edges/language).
- `500` — Failed to parse LLM response.
- `502` — LLM / Bedrock infrastructure failure.

## Development notes

- The LLM call is implemented in `services/llm_service.py` using `litellm` and returns strict JSON with `code`, `explanation`, and `dryRun` fields. The service includes a non-LLM fallback for offline or failed LLM calls.
- Validators ensure the `nodes` array is non-empty and that edges reference valid node ids.
- CORS allows `FRONTEND_ORIGIN` and `*` origins by default (adjust for production).

## Troubleshooting

- If the LLM returns unparsable output, the server may respond `500` — check logs for the raw model output and the fallback behavior.
- Ensure AWS credentials and `BEDROCK_MODEL_ID` are set when using real Bedrock models.

## Contributing

Contributions are welcome. Please open an issue or PR and include a short description and reproduction steps.

## License

This repository does not include a license file. Add one if you plan to open-source the project.
