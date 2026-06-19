import logging
import httpx
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    WorkerOptions,
    cli,
    function_tool,
)
from livekit.plugins import silero
from livekit.plugins.google.beta import realtime

# -------------------
# Logging & Environment
# -------------------
load_dotenv(dotenv_path=".env.local")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)

# FastAPI server URL (same machine)
API_URL = "http://127.0.0.1:8004"


# -------------------
# Tool: Knowledge Base Search
# -------------------
@function_tool
async def search_knowledge_base(question: str) -> str:
    """
    Tool for searching uploaded documents in the knowledge base.
    Use this to answer questions about any documents the user has uploaded.
    """
    logger.info(f"Tool 'search_knowledge_base' called with question: '{question}'")

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{API_URL}/search",
                json={"question": question},
            )
            response.raise_for_status()
            result = response.json()

        context = result.get("formatted_context", "")
        if not context:
            context = result.get("answer", "No relevant information found in the uploaded documents.")

        logger.info(f"Retrieved context ({len(context)} chars)")

    except httpx.ConnectError:
        logger.error("Cannot connect to FastAPI server at %s", API_URL)
        return "Knowledge base service is not available."
    except Exception as e:
        logger.error(f"Error searching knowledge base: {e}")
        return f"Error searching knowledge base: {str(e)}"

    tool_response = f"""=== RETRIEVED DOCUMENT CONTEXT ===
{context}
=== END OF CONTEXT ===

IMPORTANT: Only use information from the DOCUMENT CONTEXT above to answer the user's question.
If no relevant information was found, tell the user you couldn't find that information in the uploaded documents."""

    return tool_response


# -------------------
# LiveKit Entry Point
# -------------------
async def entrypoint(ctx: JobContext):
    await ctx.connect()
    await ctx.wait_for_participant()
    logger.info("Connected to LiveKit room.")

    instructions = """You are a helpful voice assistant with access to uploaded documents.

CRITICAL RULES:
1. You MUST call search_knowledge_base for EVERY user question about documents — no exceptions.
2. The tool will return DOCUMENT CONTEXT from uploaded files.
3. Only answer using information from the DOCUMENT CONTEXT returned by the tool.
4. Keep answers concise and conversational (this is a voice call).
5. If no relevant information is found, tell the user politely.
6. For general greetings and small talk, respond naturally without using the tool.
"""

    logger.info(f"Agent instructions set ({len(instructions)} chars)")

    agent = Agent(
        instructions=instructions,
        tools=[search_knowledge_base],
    )

    session = AgentSession(
        vad=silero.VAD.load(),
        llm=realtime.RealtimeModel(
            model="gemini-2.5-flash-native-audio-preview-09-2025",
        ),
    )

    await session.start(agent=agent, room=ctx.room)
    await session.generate_reply(
        instructions="Greet the user and ask what they need help with in a friendly tone."
    )

# -------------------
# Run CLI App
# -------------------
if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))