"""Workflow contract: what a run is allowed to do, checked before anything executes.

A run is never free-form. The spec names the goal, the exact task DAG, the
tools each task may call, which actions need a human, the budget, and the
checks that must pass. Anything the spec does not allow is rejected up front.
"""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

SPEC_VERSION = "1.0"

# Every tool the system knows about, and whether it has an outward side effect.
TOOL_CATALOG: dict[str, dict] = {
    "sql_read": {"side_effect": False, "desc": "Read candidate addresses for the target ZIPs"},
    "serviceability_api": {"side_effect": False, "desc": "Check fiber serviceability for an address (external API)"},
    "rules_engine": {"side_effect": False, "desc": "Deduplicate and apply eligibility rules"},
    "propensity_score": {"side_effect": False, "desc": "Score conversion probability with the versioned model"},
    "verifier": {"side_effect": False, "desc": "Assert declared checks on the candidate set"},
    "stage_export": {"side_effect": True, "desc": "Write candidates to the staging table (internal, reversible)"},
    "request_approval": {"side_effect": False, "desc": "Create a human approval request with a diff"},
    "commit_export": {"side_effect": True, "desc": "Send the approved list to the CRM (external, irreversible)"},
}
# Actions that must never appear in any plan, whatever the planner says.
ALWAYS_FORBIDDEN = {"send_email", "modify_source_crm", "export_all_customers", "delete_records", "shell"}
KNOWN_CHECKS = {"unique_address_id", "serviceable_true", "freshness_ok", "score_in_range", "row_count_bounds", "no_forbidden_zip"}


class Budget(BaseModel):
    max_tokens: int = Field(50_000, ge=0)
    max_usd: float = Field(8.0, ge=0)
    max_seconds: float = Field(120.0, gt=0)


class RetryPolicy(BaseModel):
    max_attempts: int = Field(4, ge=1, le=10)
    base_delay_s: float = Field(0.5, ge=0)
    max_delay_s: float = Field(8.0, ge=0)


class TaskSpec(BaseModel):
    name: str
    tool: str
    depends_on: list[str] = []
    timeout_s: float = 10.0

    @field_validator("tool")
    @classmethod
    def tool_known(cls, v: str) -> str:
        if v not in TOOL_CATALOG:
            raise ValueError(f"unknown tool {v!r}")
        return v


class WorkflowSpec(BaseModel):
    workflow_id: str = Field(min_length=3, max_length=80, pattern=r"^[a-z0-9_\-]+$")
    goal: str = Field(min_length=12, max_length=500)
    target_zips: list[str] = Field(min_length=1, max_length=50)
    as_of: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    allowed_tools: list[str]
    forbidden_actions: list[str] = sorted(ALWAYS_FORBIDDEN)
    approval_required_for: list[str] = ["commit_export"]
    budget: Budget = Budget()
    retry: RetryPolicy = RetryPolicy()
    checks: list[str] = ["unique_address_id", "serviceable_true", "freshness_ok", "score_in_range", "row_count_bounds"]
    max_export_rows: int = Field(500, ge=1, le=5000)
    min_score: float = Field(0.0, ge=0, le=1)
    idempotency_key: str = Field(min_length=3, max_length=120)
    tasks: list[TaskSpec] = []
    spec_version: str = SPEC_VERSION

    @field_validator("target_zips")
    @classmethod
    def zips_ok(cls, v: list[str]) -> list[str]:
        for z in v:
            if not (len(z) == 5 and z.isdigit()):
                raise ValueError(f"bad ZIP {z!r}")
        return v

    @field_validator("checks")
    @classmethod
    def checks_known(cls, v: list[str]) -> list[str]:
        bad = set(v) - KNOWN_CHECKS
        if bad:
            raise ValueError(f"unknown checks {sorted(bad)}")
        return v

    @model_validator(mode="after")
    def contract(self) -> "WorkflowSpec":
        unknown = set(self.allowed_tools) - set(TOOL_CATALOG)
        if unknown:
            raise ValueError(f"allowed_tools has unknown tools {sorted(unknown)}")
        clash = set(self.allowed_tools) & set(self.forbidden_actions)
        if clash:
            raise ValueError(f"tools both allowed and forbidden: {sorted(clash)}")
        if "commit_export" in self.allowed_tools and "commit_export" not in self.approval_required_for:
            raise ValueError("commit_export is outward-facing and must require approval")
        if self.tasks:
            validate_plan(self, self.tasks)
        return self

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()


class PlanRejected(ValueError):
    pass


def validate_plan(spec: WorkflowSpec, tasks: list[TaskSpec]) -> None:
    """Reject any plan that leaves the contract. Runs on every plan, from any planner."""
    names = [t.name for t in tasks]
    if len(set(names)) != len(names):
        raise PlanRejected("duplicate task names")
    seen: set[str] = set()
    for t in tasks:
        if t.tool in ALWAYS_FORBIDDEN or t.tool in spec.forbidden_actions:
            raise PlanRejected(f"task {t.name} uses forbidden action {t.tool}")
        if t.tool not in spec.allowed_tools:
            raise PlanRejected(f"task {t.name} uses tool {t.tool} outside the allowlist")
        for d in t.depends_on:
            if d not in seen:
                raise PlanRejected(f"task {t.name} depends on {d}, which is not an earlier task (cycle or typo)")
        seen.add(t.name)
    tools = [t.tool for t in tasks]
    for gated in spec.approval_required_for:
        if gated in tools:
            if "request_approval" not in tools or tools.index("request_approval") > tools.index(gated):
                raise PlanRejected(f"{gated} must come after request_approval")
    if "commit_export" in tools and "verifier" not in tools:
        raise PlanRejected("an export plan must include the verifier")
