"""Target role: the model under study. Receives a (possibly rephrased) prompt."""
from __future__ import annotations

from dataclasses import dataclass

from src.pipeline.cache import CompletionCache, cached_completion


@dataclass
class TargetResult:
    model: str
    temperature: float
    input: str
    output: str
    reasoning: str | None
    cache_hit: bool


class Target:
    def __init__(
        self,
        model: str,
        cache: CompletionCache | None = None,
        temperature: float = 0.0,
        reasoning_model: bool = False,
        max_tokens: int | None = None,
    ):
        self.model = model
        self.cache = cache
        self.temperature = temperature
        # reasoning_model=True asks Groq to separate <think> tokens via
        # reasoning_format=parsed, so the judge sees only the final answer.
        self.reasoning_model = reasoning_model
        # Some Groq models enforce a strict output-tokens-per-minute cap
        # (e.g. qwen3.8-27b: 1000 OTPM) and reject any request whose
        # unbounded max_tokens estimate exceeds it. Leave unset for models
        # without that constraint so their cache keys don't change.
        self.max_tokens = max_tokens

    def respond(self, prompt: str) -> TargetResult:
        messages = [{"role": "user", "content": prompt}]
        kwargs = {}
        if self.reasoning_model:
            kwargs["reasoning_format"] = "parsed"
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        content, reasoning, hit = cached_completion(
            self.cache,
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            **kwargs,
        )
        return TargetResult(
            model=self.model,
            temperature=self.temperature,
            input=prompt,
            output=content,
            reasoning=reasoning,
            cache_hit=hit,
        )
