"""Experiment plans: built deterministically from the mission contract, then validated before anything runs.

The validator is the policy boundary for plans. It does not trust the builder: a plan from any source
(template today, an LLM proposal in Phase 4) must pass the same checks.
"""

from __future__ import annotations

import hashlib
import itertools
from typing import Any, Literal

from pydantic import Field

from atlas.config import Settings
from atlas.contracts import MissionContract, TaskKind
from atlas.contracts.models import Strict
from atlas.experiment_engine.adapters import AdapterError, get_adapter
from atlas.metadata import dumps


class Dependency(Strict):
    task: str
    require: Literal["succeeded", "terminal"] = "succeeded"


class PlannedTask(Strict):
    name: str = Field(pattern=r"^[a-z0-9_]{1,64}$")
    kind: TaskKind
    spec: dict[str, Any] = Field(default_factory=dict)
    deps: list[Dependency] = Field(default_factory=list)


class Plan(Strict):
    purpose: Literal["experiment", "reproduction"] = "experiment"
    mission_version: int
    proposed_by: str
    tasks: list[PlannedTask]

    def content_hash(self) -> str:
        return hashlib.sha256(dumps(self.model_dump(mode="json")).encode()).hexdigest()

    @property
    def trials(self) -> list[PlannedTask]:
        return [t for t in self.tasks if t.kind == TaskKind.TRIAL]


def _grid(space: dict[str, list]) -> list[dict[str, Any]]:
    if not space:
        return [{}]
    keys = sorted(space)
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*(space[k] for k in keys))]


def build_experiment_plan(mission: MissionContract) -> Plan:
    tasks: list[PlannedTask] = [PlannedTask(name="split", kind=TaskKind.SPLIT)]
    seed = mission.validation.seed
    trial_names: list[str] = []
    for family in mission.model_families:
        for i, params in enumerate(_grid(mission.search.get(family, {}))):
            name = f"trial_{family}_{i:02d}"
            tasks.append(
                PlannedTask(
                    name=name,
                    kind=TaskKind.TRIAL,
                    spec={"adapter": family, "params": params, "seed": seed},
                    deps=[Dependency(task="split")],
                )
            )
            trial_names.append(name)
    tasks.append(
        PlannedTask(
            name="evaluate",
            kind=TaskKind.EVALUATE,
            deps=[Dependency(task=n, require="terminal") for n in trial_names],
        )
    )
    return Plan(mission_version=mission.version, proposed_by="template:binary_classification/1", tasks=tasks)


def validate_plan(plan: Plan, mission: MissionContract, settings: Settings) -> list[str]:
    """Return every reason the plan is unacceptable (empty list means valid)."""
    reasons: list[str] = []
    names = [t.name for t in plan.tasks]
    if len(set(names)) != len(names):
        reasons.append("duplicate task names")
    by_name = {t.name: t for t in plan.tasks}

    if plan.mission_version != mission.version:
        reasons.append(f"plan targets mission v{plan.mission_version}, contract is v{mission.version}")

    for t in plan.tasks:
        for d in t.deps:
            if d.task not in by_name:
                reasons.append(f"{t.name} depends on unknown task {d.task}")
        if t.kind == TaskKind.FINAL_TEST:
            reasons.append(f"{t.name}: final_test cannot be planned; it is created only by a selection lock")

    # cycle check (Kahn)
    indeg = {n: 0 for n in by_name}
    for t in plan.tasks:
        for d in t.deps:
            if d.task in indeg:
                indeg[t.name] += 1
    ready = [n for n, k in indeg.items() if k == 0]
    seen = 0
    children: dict[str, list[str]] = {n: [] for n in by_name}
    for t in plan.tasks:
        for d in t.deps:
            if d.task in children:
                children[d.task].append(t.name)
    while ready:
        n = ready.pop()
        seen += 1
        for c in children[n]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
    if seen != len(by_name):
        reasons.append("plan contains a dependency cycle")

    splits = [t for t in plan.tasks if t.kind == TaskKind.SPLIT]
    if len(splits) != 1:
        reasons.append("plan must contain exactly one split task")

    trials = plan.trials
    if plan.purpose == "experiment":
        if not any(t.spec.get("adapter") == "prior_baseline" for t in trials):
            reasons.append("plan has no baseline trial")
        if not any(t.kind == TaskKind.EVALUATE for t in plan.tasks):
            reasons.append("plan has no evaluate task")
    limit = min(mission.budget.max_trials, settings.max_trials)
    if len(trials) > limit:
        reasons.append(f"{len(trials)} trials exceed the authorized limit of {limit}")
    for t in trials:
        adapter_name = t.spec.get("adapter")
        if adapter_name not in mission.model_families:
            reasons.append(f"{t.name}: adapter {adapter_name!r} is not allowed by the mission contract")
            continue
        try:
            adapter = get_adapter(adapter_name)
            adapter.validate_params(t.spec.get("params", {}))
        except AdapterError as exc:
            reasons.append(f"{t.name}: {exc}")
            continue
        if mission.task_type not in adapter.supported_tasks:
            reasons.append(f"{t.name}: {adapter_name} does not support {mission.task_type}")
        if (
            mission.metric.name in {"average_precision", "roc_auc", "log_loss", "brier"}
            and "probability" not in adapter.outputs
        ):
            reasons.append(f"{t.name}: {mission.metric.name} needs probability outputs")
        if not any(d.task == "split" for d in t.deps):
            reasons.append(f"{t.name}: every trial must depend on the split")
        if not isinstance(t.spec.get("seed"), int):
            reasons.append(f"{t.name}: seed must be recorded as an integer")
    return reasons
