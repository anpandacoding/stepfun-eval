"""Stop sequence and max token policies."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StopConfig:
    max_tokens: int = 256
    stop_sequences: list[str] = field(default_factory=lambda: ["</final>", "\n\nProblem"])
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    repetition_penalty: float | None = None

    def to_api_kwargs(self) -> dict:
        kwargs = {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
        }
        if self.stop_sequences:
            kwargs["stop"] = self.stop_sequences
        if self.repetition_penalty is not None:
            kwargs["extra_body"] = {"repetition_penalty": self.repetition_penalty}
        return kwargs
