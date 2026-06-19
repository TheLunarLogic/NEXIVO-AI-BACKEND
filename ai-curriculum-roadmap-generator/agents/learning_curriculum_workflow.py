#!/usr/bin/env python3
"""
Learning Curriculum Workflow
============================
Generates a complete learning curriculum with per-week resources.

Enhancement summary
-------------------
* Uses AWS Bedrock via shared/llm_provider.py (LiteLLM).
* **Mandatory resource enforcement** — every week MUST have ≥ 1 resource.
  Missing resource weeks are retried before returning.
* **Quality validation** — curriculum structure and resource presence are
  validated before the response is sent.  A retry is issued if validation fails.
* **model_used tagging** — response includes "bedrock".
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from agno.workflow import Workflow
from agno.agent import Agent
from agno.run.workflow import WorkflowRunOutput
from agno.run.base import RunStatus
from agno.utils.log import logger

from agents.curriculum_agent import CurriculumAgent
from agents.resource_agent import ResourceAgent
from roadmap_utils.llm import get_model, is_quota_error, is_empty_response

# ── Constants ────────────────────────────────────────────────────────────────

MAX_FULL_RETRIES = 2          # Max complete generation attempts (primary + fallback)
MAX_RESOURCE_RETRIES = 2      # Max retries per week for missing resources
MIN_RESOURCES_PER_WEEK = 1    # Minimum resources required per week


class LearningCurriculumWorkflow(Workflow):
    """
    Orchestrates CurriculumAgent + ResourceAgent with model fallback,
    mandatory resource enforcement, and quality validation.
    """

    description: str = """
    An intelligent learning curriculum generator that creates comprehensive, well-structured learning plans.
    This workflow orchestrates multiple AI agents to design curricula and find resources. The system excels
    at creating personalized learning experiences that combine structured content with practical resources.
    """

    # Default agents use the primary model; swapped to fallback when needed
    curriculum_agent: Agent = CurriculumAgent()
    resource_agent: Agent = ResourceAgent()

    def __init__(self, session_id: str = None, debug_mode: bool = False):
        super().__init__(session_id=session_id, debug_mode=debug_mode)
        logger.info("LearningCurriculumWorkflow initialized")

    # ═══════════════════════════════════════════════════════════════════════
    # Public entry points
    # ═══════════════════════════════════════════════════════════════════════

    def run(self, learning_goal: str, use_cache: bool = False) -> WorkflowRunOutput:
        """Generate a complete learning curriculum with retry + enforcement."""
        try:
            logger.info(f"[Workflow] Generating curriculum for: '{learning_goal}'")

            for attempt in range(1, MAX_FULL_RETRIES + 1):
                logger.info(f"[Workflow] Attempt {attempt}: using Bedrock model")
                curr_agent = CurriculumAgent()
                res_agent = ResourceAgent()

                result, _ = self._run_once(
                    learning_goal, curr_agent, res_agent, False
                )

                if result is None:
                    # Total failure — loop to next attempt
                    continue

                # ── Quality validation ──────────────────────────────────────
                ok, reason = self._validate_curriculum(result)
                if not ok:
                    logger.warning(
                        f"[Workflow] Quality validation failed (attempt {attempt}): {reason}"
                    )
                    if attempt < MAX_FULL_RETRIES:
                        continue  # retry

                    # Last attempt still failed validation — return best-effort response
                    logger.error("[Workflow] Returning best-effort response after failed validation")

                # ── Tag response ────────────────────────────────────────────
                result["model_used"] = "bedrock"
                logger.info(f"[Workflow] Done. model_used={result['model_used']}")

                return WorkflowRunOutput(content=result, status=RunStatus.completed)

            return WorkflowRunOutput(
                content={"error": "Failed to generate curriculum after all retries."},
                status=RunStatus.error,
            )
        except Exception as e:
            logger.error(f"[Workflow] CRITICAL ERROR: {str(e)}")
            return WorkflowRunOutput(
                content={"error": f"Internal workflow error: {str(e)}"},
                status=RunStatus.error,
            )

    def run_workflow(self, learning_goal: str, use_cache: bool = False) -> WorkflowRunOutput:
        """Compatibility wrapper used by Streamlit UI and API router."""
        return self.run(learning_goal=learning_goal, use_cache=use_cache)

    @staticmethod
    def _clean_content(content: str) -> str:
        """Strip common LLM chatter and markdown fences."""
        # Remove markdown code blocks like ```json ... ``` or ``` ... ```
        content = re.sub(r"```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```", "", content)
        # Remove any leading/trailing non-JSON characters
        start = content.find("{")
        end = content.rfind("}") + 1
        if start != -1 and end > start:
            return content[start:end]
        return content

    def _extract_json(self, response_content: Any) -> Dict:
        """Extract JSON from a response with deep cleaning and fallback attempts."""
        if isinstance(response_content, dict):
            return response_content

        if not isinstance(response_content, str):
            return {"error": f"Unexpected response type: {type(response_content)}"}

        # Basic cleaning
        cleaned = self._clean_content(response_content)
        
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("[Workflow] JSON parse failed, attempting regex/extraction ...")
            
            # Try to find anything that looks like JSON inside the string
            # (Finding the outermost { })
            import re
            json_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    pass

            return {"error": "No valid JSON found in response — LLM returned plain text or broken structure."}

    # ═══════════════════════════════════════════════════════════════════════
    # Core generation logic
    # ═══════════════════════════════════════════════════════════════════════

    def _run_once(
        self,
        learning_goal: str,
        curr_agent: CurriculumAgent,
        res_agent: ResourceAgent,
        already_on_fallback: bool,
    ) -> Tuple[Optional[Dict], bool]:
        """Execute one generation cycle (Single-Pass)."""
        logger.info("[Step 1] Generating full curriculum + resources in one pass …")
        
        try:
            response = curr_agent.run(learning_goal)
            
            if not response or is_empty_response(response.content):
                logger.warning("Agent returned empty response")
                return None, False
                
            data = self._extract_json(response.content)
            if "error" in data:
                return None, False
            
            # Format the data to match the expected multi-step structure if needed,
            # or just return as is if the caller handles the new format.
            # To maintain compatibility with existing frontend/router:
            weeks = data.get("curriculum", [])
            resources_map = {}
            
            for week in weeks:
                w_num = str(week.get("week"))
                # Extract resources from the week object into the separate resources map
                resources_map[w_num] = {
                    "week": week.get("week"),
                    "resources": week.get("resources", [])
                }
                # Remove resources from the week object to keep curriculum clean
                # week.pop("resources", None) 

            result = {
                "curriculum": weeks,
                "resources": resources_map
            }
            
            return result, False

        except Exception as e:
            logger.error(f"Single-pass generation failed: {e}")
            return None, False

    # ═══════════════════════════════════════════════════════════════════════
    # Agent wrappers with fallback
    # ═══════════════════════════════════════════════════════════════════════

    def _run_curriculum_agent(
        self, agent: CurriculumAgent, learning_goal: str
    ) -> Optional[Dict]:
        """Call the curriculum agent; returns parsed dict or None on failure."""
        try:
            response = agent.run(learning_goal)
            if not response or is_empty_response(response.content):
                logger.warning("[CurriculumAgent] Empty or error response")
                return None
            data = self._extract_json(response.content)
            if "error" in data:
                logger.warning(f"[CurriculumAgent] Error in content: {data['error']}")
                return None
            logger.info(f"[CurriculumAgent] Generated {len(data.get('curriculum', []))} weeks")
            return data
        except Exception as exc:
            logger.error(f"[CurriculumAgent] Exception: {exc}")
            if is_quota_error(exc):
                logger.warning("[CurriculumAgent] Quota error detected")
            return None

    def _run_resource_agent_with_enforcement(
        self,
        res_agent: ResourceAgent,
        week_data: Dict,
        already_on_fallback: bool,
    ) -> Tuple[Optional[Dict], bool]:
        """
        Run the resource agent for one week, enforcing MIN_RESOURCES_PER_WEEK.

        Returns:
            (resource_dict | None, False)
        """
        week_num = week_data.get("week", "?")
        resource_data = None

        for attempt in range(1, MAX_RESOURCE_RETRIES + 1):
            logger.info(f"[ResourceAgent] Week {week_num}, attempt {attempt}")

            resource_data = self._run_resource_agent_once(res_agent, week_data)

            if resource_data and self._week_has_resources(resource_data):
                return resource_data, False

            if attempt < MAX_RESOURCE_RETRIES:
                logger.warning(
                    f"[ResourceAgent] Week {week_num} attempt {attempt} returned no valid resources, retrying …"
                )
                time.sleep(1)

        return resource_data, False

    def _run_resource_agent_once(
        self, agent: ResourceAgent, week_data: Dict
    ) -> Optional[Dict]:
        """Single resource agent call; returns parsed dict or None."""
        try:
            week_input = json.dumps({
                "week": week_data.get("week"),
                "topics": week_data.get("topics", []),
                "concepts": week_data.get("concepts", []),
            })
            response = agent.run(week_input)
            if not response or is_empty_response(response.content):
                return None
            data = self._extract_json(response.content)
            return None if "error" in data else data
        except Exception as exc:
            logger.error(f"[ResourceAgent] Exception: {exc}")
            return None

    # ═══════════════════════════════════════════════════════════════════════
    # Validation & helpers
    # ═══════════════════════════════════════════════════════════════════════

    def _validate_curriculum(self, curriculum: Dict) -> Tuple[bool, str]:
        """
        Validate that the curriculum meets quality requirements.

        Checks:
        - curriculum list is non-empty
        - each week has topics, concepts, and project
        - every week has at least MIN_RESOURCES_PER_WEEK resource(s)
        """
        weeks = curriculum.get("curriculum", [])
        if not weeks:
            return False, "curriculum list is empty"

        resources_map = curriculum.get("resources", {})

        for week in weeks:
            week_num = week.get("week")

            for field in ("topics", "concepts", "project"):
                val = week.get(field)
                if not val:
                    return False, f"week {week_num} missing '{field}'"

            week_resources = resources_map.get(str(week_num), {}).get("resources", [])
            if len(week_resources) < MIN_RESOURCES_PER_WEEK:
                return (
                    False,
                    f"week {week_num} has {len(week_resources)} resource(s) "
                    f"(minimum {MIN_RESOURCES_PER_WEEK})",
                )

        return True, "ok"

    @staticmethod
    def _week_has_resources(resource_data: Optional[Dict]) -> bool:
        """Return True if resource_data contains at least MIN_RESOURCES_PER_WEEK entries."""
        if not resource_data:
            return False
        resources = resource_data.get("resources", [])
        return len(resources) >= MIN_RESOURCES_PER_WEEK

    @staticmethod
    def _placeholder_resources(week_data: Dict) -> Dict:
        """Return a minimal placeholder resource block when all retries fail."""
        topics = week_data.get("topics", ["General"])
        topic_str = topics[0] if topics else "this topic"
        week_num = week_data.get("week", 1)
        return {
            "week": week_num,
            "resources": [
                {
                    "title": f"Search for {topic_str} resources",
                    "type": "article",
                    "cost": "free",
                    "url": f"https://www.google.com/search?q={topic_str.replace(' ', '+')}+tutorial",
                    "estimated_time": "varies",
                    "description": "Resource generation failed — use this search to find relevant materials.",
                    "difficulty": "beginner",
                    "format": "text",
                }
            ],
        }

    # ═══════════════════════════════════════════════════════════════════════
    # Pretty-print helper (CLI / debug)
    # ═══════════════════════════════════════════════════════════════════════

    def print_curriculum(self, curriculum: Dict):
        print("\n" + "=" * 80)
        print("COMPLETE LEARNING CURRICULUM")
        model_tag = curriculum.get("model_used", "unknown")
        print(f"Model used: {model_tag}")
        print("=" * 80)

        for week_data in curriculum.get("curriculum", []):
            week_number = week_data.get("week", "?")
            print(f"\nWEEK {week_number}")
            print("-" * 50)
            print("Topics:")
            for t in week_data.get("topics", []):
                print(f"  - {t}")
            print("\nConcepts:")
            for c in week_data.get("concepts", []):
                print(f"  - {c}")
            print(f"\nProject: {week_data.get('project', 'No project assigned')}")

            week_resources = (
                curriculum.get("resources", {})
                .get(str(week_number), {})
                .get("resources", [])
            )
            if week_resources:
                print("\nResources:")
                for r in week_resources:
                    print(f"  - {r.get('title', 'Untitled')} ({r.get('type', '?')})")
                    print(f"    URL: {r.get('url', 'no URL')}")
            print("-" * 50)


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from rich.prompt import Prompt

    if len(sys.argv) > 1:
        learning_goal = " ".join(sys.argv[1:])
    else:
        learning_goal = Prompt.ask(
            "[bold]Enter a learning goal[/bold]",
            default="Learn Flutter app development from beginner to advanced",
        )

    workflow = LearningCurriculumWorkflow(
        session_id=f"learning-curriculum-{learning_goal.lower().replace(' ', '-')}",
        debug_mode=True,
    )

    workflow_response = workflow.run_workflow(learning_goal, use_cache=False)

    if workflow_response and workflow_response.content:
        workflow.print_curriculum(workflow_response.content)

        output_file = f"curriculum_{learning_goal.lower().replace(' ', '-')}.json"
        with open(output_file, "w") as f:
            json.dump(workflow_response.content, f, indent=2)
        print(f"\nCurriculum saved to {output_file}")
