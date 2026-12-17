"""Opt-in Server-Timing metrics scoped to one chat request."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter


@dataclass
class ChatProfile:
    durations: dict[str, float] = field(default_factory=dict)
    cache: str | None = None

    def header(self) -> str:
        metrics = [f"{name};dur={ms:.3f}" for name, ms in self.durations.items()]
        if self.cache:
            metrics.append(f'cache;desc="{self.cache}"')
        return ", ".join(metrics)


_current: ContextVar[ChatProfile | None] = ContextVar("chat_profile", default=None)


@contextmanager
def profile_chat(enabled: bool) -> Iterator[ChatProfile | None]:
    if not enabled:
        yield None
        return
    profile = ChatProfile()
    token = _current.set(profile)
    try:
        with measure("total"):
            yield profile
    finally:
        _current.reset(token)


@contextmanager
def measure(stage: str) -> Iterator[None]:
    profile = _current.get()
    if profile is None:
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = (perf_counter() - start) * 1000
        profile.durations[stage] = profile.durations.get(stage, 0.0) + elapsed


def record_cache(status: str) -> None:
    profile = _current.get()
    if profile is not None:
        profile.cache = status
