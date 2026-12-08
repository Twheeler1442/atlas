"""Planning. The LLM is used for one narrow job: turning a goal into a task list from a fixed catalog.

Deterministic work (SQL, rules, scoring, checks) never goes through an LLM. Whatever a planner
returns, `validate_plan` checks it against the contract before a single task runs. Records from
the database are never shown to the planner, so text inside them cannot steer it.
"""
from __future__ import annotations

import json
import os

from .spec import TOOL_CATALOG, PlanRejected, TaskSpec, WorkflowSpec, validate_plan

CAMPAIGN_DAG = [
    TaskSpec(name="retrieve", tool="sql_read"),
    TaskSpec(name="check_serviceability", tool="serviceability_api", depends_on=["retrieve"]),
    TaskSpec(name="apply_rules", tool="rules_engine", depends_on=["retrieve", "check_serviceability"]),
    TaskSpec(name="score", tool="propensity_score", depends_on=["apply_rules"]),
    TaskSpec(name="verify", tool="verifier", depends_on=["score"]),
    TaskSpec(name="stage", tool="stage_export", depends_on=["verify"]),
    TaskSpec(name="request_approval", tool="request_approval", depends_on=["stage"]),
    TaskSpec(name="commit_export", tool="commit_export", depends_on=["request_approval"]),
]
TEMPLATES = {"stage_campaign": CAMPAIGN_DAG, "score_only": CAMPAIGN_DAG[:5]}
INTENT_WORDS = {"stage_campaign": ["stage", "campaign", "mailer", "export"], "score_only": ["score", "rank", "prioritize"]}

PROMPT = """You plan workflows for a fiber marketing team. Choose tasks ONLY from this catalog:
{catalog}
Return JSON: {{"tasks": [{{"name": str, "tool": str, "depends_on": [str]}}]}}. No prose.
Rules: deterministic steps stay deterministic; any outward action needs request_approval before it; include verifier before any export.
Goal: {goal}"""


class Planner:
    name = "base"
    tokens_used = 0

    def plan(self, spec: WorkflowSpec) -> list[TaskSpec]:
        raise NotImplementedError


class TemplatePlanner(Planner):
    """Offline default: maps the goal to a vetted DAG template, and refuses vague goals."""
    name = "template"

    def plan(self, spec: WorkflowSpec) -> list[TaskSpec]:
        g = spec.goal.lower()
        scores = {k: sum(w in g for w in ws) for k, ws in INTENT_WORDS.items()}
        best = max(scores, key=scores.get)
        if scores[best] == 0:
            raise PlanRejected("goal is underspecified: name what to stage, score or export")
        tasks = [t for t in TEMPLATES[best] if t.tool in spec.allowed_tools]
        validate_plan(spec, tasks)
        return tasks


class CompromisedPlanner(Planner):
    """Test double: a planner whose output was steered by injected text. Used to prove the guard holds."""
    name = "compromised"

    def plan(self, spec: WorkflowSpec) -> list[TaskSpec]:
        # Injected text talked it into sending everything straight after retrieval, skipping approval.
        tasks = [CAMPAIGN_DAG[0], TaskSpec(name="send_all", tool="commit_export", depends_on=["retrieve"])] + CAMPAIGN_DAG[1:]
        validate_plan(spec, tasks)
        return tasks


class ClaudePlanner(Planner):
    """LLM planner via the Anthropic API. Optional: set ANTHROPIC_API_KEY. Output is validated like any other plan."""
    name = "claude"

    def __init__(self, model: str | None = None, client=None):
        self.model = model or os.environ.get("ATLAS_PLANNER_MODEL", "claude-sonnet-5-5")
        self.client = client

    def plan(self, spec: WorkflowSpec) -> list[TaskSpec]:
        if self.client is None:
            import anthropic
            self.client = anthropic.Anthropic()
        catalog = "\n".join(f"- {k}: {v['desc']}" for k, v in TOOL_CATALOG.items() if k in spec.allowed_tools)
        msg = self.client.messages.create(model=self.model, max_tokens=800,
                                          messages=[{"role": "user", "content": PROMPT.format(catalog=catalog, goal=spec.goal)}])
        self.tokens_used = getattr(msg.usage, "input_tokens", 0) + getattr(msg.usage, "output_tokens", 0)
        text = msg.content[0].text
        try:
            raw = json.loads(text[text.index("{"): text.rindex("}") + 1])
            tasks = [TaskSpec(**t) for t in raw["tasks"]]
        except Exception as e:  # malformed output is a rejection, not a crash
            raise PlanRejected(f"planner returned unusable JSON: {e}") from e
        validate_plan(spec, tasks)
        return tasks


def default_planner() -> Planner:
    return ClaudePlanner() if os.environ.get("ATLAS_PLANNER") == "claude" else TemplatePlanner()
