from agno.agent import Agent, RunOutput
from agno.run.base import RunStatus
from agno.utils.log import logger
from roadmap_utils.llm import get_model

# --- Define Pydantic Models for Output Structure ---

RESOURCE_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "week": {
            "type": "integer",
            "description": "The week number (ranging from 1 to 12)."
        },
        "resources": {
            "type": "array",
            "description": "List of learning resources for the week.",
            "items": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "The title of the resource."
                    },
                    "url": {
                        "type": "string",
                        "description": "The URL to access the resource."
                    },
                    "type": {
                        "type": "string",
                        "description": "The type of resource (video, article, course, documentation, etc.)."
                    },
                    "cost": {
                        "type": "string",
                        "description": "Whether the resource is free or paid."
                    },
                    "estimated_time": {
                        "type": "string",
                        "description": "Estimated time to complete the resource (optional)."
                    }
                },
                "required": ["title", "url", "type", "cost"]
            }
        }
    },
    "required": ["week", "resources"]
}

class ResourceAgent(Agent):
    """
    An agent designed to find and recommend high-quality learning resources
    based on the weekly topics and concepts provided by the CurriculumAgent.
    """

    def __init__(self, model_override=None):
        """
        Initializes the ResourceAgent.

        Args:
            model_override: Optional model instance to use instead of the default.
                            Pass get_fallback_model() to use Gemma 3-4B.
        """
        agent_name = "resource-finder"
        agent_description = "Finds and recommends high-quality learning resources for each week's topics and concepts."

        agent_instructions = """
You are an expert learning resource curator. Your job is to provide high-quality learning resources for a provided curriculum.

For each week in the curriculum, you must provide 3-5 high-quality resources (documentation, videos, tutorials).

### Resource Requirements
For **each resource**:
- `title`: Clear title
- `type`: "documentation", "video", "tutorial", "article", "exercise", "book", "course"
- `cost`: "free", "freemium", "paid"
- `url`: Direct link (use well-known high-quality sites like MDN, YouTube, Official Docs, Coursera, etc.)
- `estimated_time`: e.g., "2 hours"
- `description`: Brief summary
- `difficulty`: "beginner", "intermediate", "advanced"
- `format`: "text", "video", "interactive"

### Output Format
Respond ONLY with a JSON object containing the resources mapped by week number:
{
  "resources": {
    "1": { "resources": [...] },
    "2": { "resources": [...] }
  }
}
"""
        selected_model = model_override if model_override is not None else get_model()

        # Disable slow tools to speed up response time
        agent_tools = []

        super().__init__(
            name=agent_name,
            description=agent_description,
            model=selected_model,
            instructions=agent_instructions,
            tools=agent_tools,
            add_datetime_to_context=False,
            use_json_mode=True,
        )

    def process(self, week_data: dict) -> RunOutput:
        """
        Processes the weekly topic data to find relevant learning resources.

        Args:
            week_data (dict): A dictionary containing the week number, topics, concepts, and optional project.
                             Expected format:
                             {
                                 "week": 1,
                                 "topics": ["Topic 1", "Topic 2"],
                                 "concepts": ["Concept 1", "Concept 2", "Concept 3"],
                                 "project": "Optional project description"
                             }

        Returns:
            RunOutput: The response from the agent. If successful and validation passes,
                         `content` will be a JSON object with the week number and recommended resources.
                         Otherwise, `content` might be the raw LLM output or an error dict,
                         and `success` will be False.
        """
        if not week_data or not isinstance(week_data, dict):
            logger.error("Invalid week data provided.")
            return RunOutput(content={"error": "Week data must be a dictionary."}, status=RunStatus.error)
        
        required_fields = ["week", "topics", "concepts"]
        for field in required_fields:
            if field not in week_data:
                logger.error(f"Missing required field: {field}")
                return RunOutput(content={"error": f"Missing required field: {field}"}, status=RunStatus.error)
        
        # Format the input for the LLM
        input_text = f"Week {week_data['week']} Topics: {', '.join(week_data['topics'])}\n"
        input_text += f"Concepts: {', '.join(week_data['concepts'])}\n"
        
        if "project" in week_data and week_data["project"]:
            input_text += f"Project: {week_data['project']}\n"
        
        logger.info(f"Finding resources for week {week_data['week']} ")
        
        response: RunOutput = self.run(input_text)
        logger.info(f"Resource agent response: {response.content}")
        
        return response
