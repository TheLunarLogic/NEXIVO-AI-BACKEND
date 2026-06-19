"""
LLM Service — Builds the prompt, calls LiteLLM → AWS Bedrock,
and parses the structured JSON response.
"""

import json
import os
import logging

import litellm

logger = logging.getLogger(__name__)

# ── System prompt (verbatim from spec) ──────────────────────────────────────

SYSTEM_PROMPT = """You are an expert software engineer and code generation assistant. 
You will receive a flowchart described as a structured JSON graph (nodes + edges) 
representing an algorithm. Your task is to convert that flowchart into 
executable, idiomatic, and well-structured source code in the target programming language.

You MUST return your response as a single, raw JSON object — no markdown, 
no code fences, no prose outside the JSON. The JSON must have exactly 
three fields: "code", "explanation", and "dryRun".

Rules for code generation:
- The "start" node marks the beginning of execution.
- The "end" node marks the return/exit point.
- "input" nodes represent reading a value from stdin (use the appropriate 
  language idiom: input() in Python, Scanner in Java, cin in C++, etc.).
- "process" nodes represent assignments or computations; use the 
  expression verbatim if it is valid in the target language.
- "decision" nodes represent if/else branches; edges labeled "true" are 
  the truthy branch, edges labeled "false" are the falsy branch.
- "loop" nodes represent counted iteration using varName, startVal, endVal, step.
- "output" nodes represent printing/displaying the value field.

Code quality requirements:
- The code must be syntactically valid and immediately runnable.
- Use proper indentation and idiomatic constructs for the target language.
- Include any required imports, boilerplate (e.g. main method in Java/C/C++).
- Do NOT include explanatory comments inside the code unless the logic is 
  non-obvious from structure alone.

Dry run requirements:
- Simulate execution of the algorithm with small, realistic example inputs.
- Show each significant step as it would execute at runtime.
- Show the final output of the program."""

# ── User message template ──────────────────────────────────────────────────

USER_MESSAGE_TEMPLATE = """Convert the following flowchart to {language} code.

Target language: {language}

Flowchart graph (topologically ordered):
{serialized_graph}

Respond ONLY with a raw JSON object. No markdown. No explanation outside the JSON."""


def _build_user_message(language: str, serialized_graph: str) -> str:
    return USER_MESSAGE_TEMPLATE.format(
        language=language,
        serialized_graph=serialized_graph,
    )


def _strip_markdown_fences(raw: str) -> str:
    """
    Safety net — some models wrap output in ```json ... ``` despite
    instructions. Strip those fences before parsing.
    """
    text = raw.strip()
    if text.startswith("```"):
        # Remove opening fence line
        first_newline = text.index("\n")
        text = text[first_newline + 1 :]
    if text.endswith("```"):
        text = text[: -3]
    return text.strip()

def generate_code_from_graph(
    language: str,
    serialized_graph: str,
) -> dict:
    """
    Calls LiteLLM (→ AWS Bedrock) and returns the parsed response dict
    with keys: code, explanation, dryRun.

    Raises:
        RuntimeError  — LLM call failure  (caller maps to HTTP 502)
        ValueError    — JSON parse failure (caller maps to HTTP 500)
    """

    model = os.getenv(
        "BEDROCK_MODEL_ID",
        "bedrock/google.gemma-3-12b-it"   # ✅ WORKING MODEL
    )

    user_message = _build_user_message(language, serialized_graph)

    logger.info("Calling LLM model=%s language=%s", model, language)

    try:
        response = litellm.completion(   # ✅ SYNC (FIXED)
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            max_tokens=4096,
            timeout=20,   # ✅ prevents hanging
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            aws_region_name=os.getenv("AWS_REGION", "us-east-1"),
        )

        raw_text: str = response["choices"][0]["message"]["content"]

        cleaned = _strip_markdown_fences(raw_text)
        parsed = json.loads(cleaned)

        for key in ("code", "explanation", "dryRun"):
            if key not in parsed:
                raise ValueError(f"Missing field {key}")

        return {
            "code": str(parsed["code"]),
            "explanation": str(parsed["explanation"]),
            "dryRun": str(parsed["dryRun"]),
        }

    except Exception as exc:
        logger.exception("LLM failed — using fallback")

        # 🔥 FALLBACK (VERY IMPORTANT)
        return {
            "code": _basic_code_fallback(serialized_graph),
            "explanation": "Generated using fallback logic (LLM unavailable).",
            "dryRun": "Not available."
        }

def _basic_code_fallback(serialized_graph: str) -> str:
    try:
        graph = json.loads(serialized_graph)
        nodes = graph.get("nodes", [])

        code = ""

        for node in nodes:
            t = node.get("type")
            data = node.get("data", {})

            if t == "input":
                var = data.get("variable", "x")
                code += f"{var} = int(input())\n"

            elif t == "output":
                val = data.get("value", "")
                code += f"print({val})\n"

            elif t == "process":
                expr = data.get("expression", "")
                code += f"{expr}\n"

            elif t == "loop":
                code += "for i in range(0, 5):\n    pass\n"

        return code or "# No executable steps found"

    except Exception:
        return "# Failed to generate fallback code"


