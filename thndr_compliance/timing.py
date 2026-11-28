"""Deadline and local phase timings shared by repository operations."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
from time import monotonic
from typing import Literal

TurnKind = Literal["assessment", "chat"]
Phase = Literal["retrieval", "drafting", "synthesis", "verification"]
_request_deadline: ContextVar[float | None] = ContextVar("request_deadline", default=None)
logger = logging.getLogger("thndr_compliance")


@contextmanager
def request_until(deadline: float) -> Iterator[None]:
    existing = _request_deadline.get()
    token = _request_deadline.set(deadline if existing is None else min(existing, deadline))
    try:
        yield
    finally:
        _request_deadline.reset(token)


def request_seconds(maximum: float) -> float:
    deadline = _request_deadline.get()
    return maximum if deadline is None else max(0.0, min(maximum, deadline - monotonic()))


def request_expired() -> bool:
    return request_seconds(float("inf")) == 0


@dataclass
class TurnBudget:
    kind: TurnKind
    seconds: float
    started: float = field(default_factory=monotonic)
    timings: dict[Phase, float] = field(default_factory=dict, init=False)
    model_calls: dict[Phase, list[float]] = field(default_factory=dict, init=False)
    expired_phases: set[Phase] = field(default_factory=set, init=False)
    tool_calls: int = field(default=0, init=False)

    @property
    def deadline(self) -> float:
        return self.started + self.seconds

    def phase_deadline(self, phase: Phase) -> float:
        reserve = min(30.0, self.seconds * 0.2)
        if phase == "verification":
            return self.deadline
        return self.deadline - reserve * (1 if phase == "synthesis" else 2)

    def has_time(self, phase: Phase) -> bool:
        return monotonic() < self.phase_deadline(phase)

    def expiration_message(self, phase: Phase) -> str:
        self.expired_phases.add(phase)
        label = "time budget" if not self.has_time("verification") else f"{phase} time budget"
        return f"The {self.kind} {label} expired."

    @contextmanager
    def measure(self, phase: Phase, *, model_call: bool = False) -> Iterator[None]:
        start = monotonic()
        try:
            with request_until(self.phase_deadline(phase)):
                yield
        finally:
            end = monotonic()
            elapsed = end - start
            self.timings[phase] = self.timings.get(phase, 0.0) + elapsed
            if model_call:
                self.model_calls.setdefault(phase, []).append(round(elapsed, 2))
            if end >= self.phase_deadline(phase):
                self.expired_phases.add(phase)

    def record(self, repository: str, commit: str | None, outcomes: Mapping[str, str | None]) -> None:
        logger.info(
            "%s repo=%s commit=%s elapsed=%.2fs retrieval=%.2fs drafting=%.2fs "
            "synthesis=%.2fs verification=%.2fs tool_calls=%d model_calls=%s expired_phases=%s outcomes=%s",
            self.kind, repository, commit or "unresolved", monotonic() - self.started,
            self.timings.get("retrieval", 0.0), self.timings.get("drafting", 0.0),
            self.timings.get("synthesis", 0.0), self.timings.get("verification", 0.0),
            self.tool_calls, self.model_calls, sorted(self.expired_phases), dict(outcomes),
        )
