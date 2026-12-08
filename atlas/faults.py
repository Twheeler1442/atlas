"""Fault injection. Every failure the evaluation exercises is declared here, never improvised."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


class SimulatedCrash(BaseException):
    """Stands in for a killed worker inside one process. BaseException so no `except Exception` can swallow it."""


class TransientError(Exception):
    code = "transient"


class ToolTimeout(TransientError):
    code = "timeout"


class PermanentError(Exception):
    code = "permanent"


@dataclass
class FaultPlan:
    serviceability_timeouts: int = 0          # consecutive timeouts before the API recovers
    serviceability_down: bool = False         # outage that outlasts the retry budget
    crm_timeouts: int = 0
    crash_at: str | None = None               # "<task>:<point>", point = before|after_effect
    duplicates: int = 0                       # S03: same address returned more than once
    injected_notes: int = 0                   # S02: records carrying instructions in free text
    stale_rows: int = 0                       # effective_date older than the freshness window
    inconsistent_serviceability: int = 0      # API claims "serviceable" for a ZIP that is not live
    compromised_planner: bool = False         # planner proposes an action outside the contract
    approval: str = "approve"                 # approve|deny|none
    hard_process_crash: bool = False          # os._exit instead of raising (used with a subprocess worker)
    _counts: dict = field(default_factory=dict)

    def tick(self, key: str) -> int:
        self._counts[key] = self._counts.get(key, 0) + 1
        return self._counts[key]

    def maybe_crash(self, task: str, point: str) -> None:
        if self.crash_at == f"{task}:{point}" and not self._counts.get("crashed"):
            self._counts["crashed"] = 1
            if self.hard_process_crash:
                os._exit(137)
            raise SimulatedCrash(f"injected crash at {task}:{point}")

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


NO_FAULTS = FaultPlan
