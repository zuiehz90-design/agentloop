"""Optional token pricing, expressed per million tokens."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from agentloop.errors import ConfigError

_KEYS = {"input_per_mtok", "output_per_mtok"}


@dataclass(frozen=True, slots=True)
class Pricing:
    input_per_mtok: float
    output_per_mtok: float

    @classmethod
    def parse(cls, value: Any) -> Pricing | None:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ConfigError("pricing must map input_per_mtok and output_per_mtok")
        unknown = sorted(set(value) - _KEYS)
        if unknown:
            raise ConfigError(f"unknown pricing key(s): {', '.join(unknown)}")
        rates: list[float] = []
        for key in ("input_per_mtok", "output_per_mtok"):
            rate = value.get(key)
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate < 0:
                raise ConfigError(f"pricing.{key} must be a non-negative number")
            rates.append(float(rate))
        return cls(input_per_mtok=rates[0], output_per_mtok=rates[1])

    def cost(self, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
        if prompt_tokens is None and completion_tokens is None:
            return None
        amount = (prompt_tokens or 0) / 1_000_000 * self.input_per_mtok
        amount += (completion_tokens or 0) / 1_000_000 * self.output_per_mtok
        return round(amount, 8)
