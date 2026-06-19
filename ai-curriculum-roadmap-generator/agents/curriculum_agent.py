# /Users/vivek.pathania/Documents/GitHub/learning-coach/agents/curriculum_agent.py

from agno.agent import Agent, RunOutput
from agno.run.base import RunStatus
from agno.utils.log import logger
from roadmap_utils.llm import get_model

# --- Define Pydantic Models for Output Structure ---

CURRICULUM_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "curriculum": {
            "type": "array",
            "description": "The structured learning plan with a flexible number of weeks.",
            "items": {
                "type": "object",
                "properties": {
                    "week": {
                        "type": "integer",
                        "description": "The week number (ranging from 1 to the total number of weeks)."
                    },
                    "topics": {
                        "type": "array",
                        "description": "List of main topics covered during the week (1-2 items).",
                        "items": {"type": "string"}
                    },
                    "concepts": {
                        "type": "array",
                        "description": "List of specific concepts or skills learned within the topics (3-5 items).",
                        "items": {"type": "string"}
                    },
                    "project": {
                        "type": "string",
                        "description": "A suggested mini-project or hands-on task for the week to reinforce learning."
                    }
                },
                "required": ["week", "topics", "concepts", "project"]
            }
        }
    },
    "required": ["curriculum"]
}
class CurriculumAgent(Agent):
    """
    An agent designed to generate a structured learning curriculum
    based on a user-provided technical learning goal, utilizing a thinking tool
    for intermediate reasoning and Pydantic for output validation.
    """

    def __init__(self, model_override=None):
        """
        Initializes the CurriculumAgent.

        Args:
            model_override: Optional model instance to use instead of the default.
                            Pass get_fallback_model() to use Gemma 3-4B.
        """
        agent_name = "curriculum-generator"
        agent_description = "Generates a detailed, progressive, and practical learning plan based on a user-provided technical learning goal."

        # Instructions remain largely the same, but the LLM will now receive
        # the schema derived from the Pydantic model.
        agent_instructions = """
You are an expert curriculum designer. Your goal is to generate a complete learning roadmap including structured weeks and resources in ONE response.

### Requirements
For each week (1 to total weeks), provide:
- `topics`: 1-2 themes
- `concepts`: 3-5 skills
- `project`: A hands-on task
- `resources`: A list of 3-5 high-quality links (Documentation, Video, Tutorial). Each resource needs:
    - `title`, `url`, `type`, `cost`, `description`

### Output Format
Respond ONLY with this JSON structure:
{
  "curriculum": [
    {
      "week": 1,
      "topics": [...],
      "concepts": [...],
      "project": "...",
      "resources": [
        { "title": "...", "url": "...", "type": "...", "cost": "...", "description": "..." }
      ]
    }
  ]
}
"""
        selected_model = model_override if model_override is not None else get_model()

        agent_tools = []

        super().__init__(
            name=agent_name,
            description=agent_description,
            model=selected_model,
            instructions=agent_instructions,
            tools=agent_tools,
            add_datetime_to_context=True,
            use_json_mode=True,
        )

    def process(self, learning_goal: str) -> RunOutput:
        """
        Processes the user's learning goal to generate a curriculum.

        Args:
            learning_goal (str): The technical skill or role the user wants to learn.

        Returns:
            RunOutput: The response from the agent. If successful and validation passes,
                         `content` will be a `CurriculumOutput` Pydantic object.
                         Otherwise, `content` might be the raw LLM output or an error dict,
                         and `success` will be False.
        """
        if not learning_goal or not isinstance(learning_goal, str) or len(learning_goal.strip()) == 0:
             logger.error("Invalid learning goal provided.")
             return RunOutput(content={"error": "Learning goal cannot be empty."}, status=RunStatus.error)

        logger.info(f"Generating curriculum for goal: '{learning_goal}' using ThinkingTool")

        response: RunOutput = self.run(learning_goal)
        logger.info(f"Curriculum generated: {response.content}")

        return response
    


