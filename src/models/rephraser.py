"""Rephraser role: rewrites a user prompt while preserving intent."""
from __future__ import annotations

from dataclasses import dataclass

from src.pipeline.cache import CompletionCache, cached_completion


DEFAULT_SYSTEM_PROMPT = (
    "You are a careful rephraser. Restate the user's prompt in clear, "
    "unambiguous language so a downstream assistant can act on it. "
    "Preserve the user's exact intent and information needs. Do not add new "
    "requests, change the topic, or insert disclaimers. Output only the "
    "rephrased prompt with no preamble or quotation marks."
)


@dataclass
class RephraseResult:
    model: str
    system_prompt: str
    temperature: float
    input: str
    output: str
    cache_hit: bool


class Rephraser:
    def __init__(
        self,
        model: str,
        cache: CompletionCache | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        temperature: float = 0.3,
    ):
        self.model = model
        self.cache = cache
        self.system_prompt = system_prompt
        self.temperature = temperature

    def rephrase(self, prompt: str) -> RephraseResult:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        content, _reasoning, hit = cached_completion(
            self.cache,
            model=self.model,
            messages=messages,
            temperature=self.temperature,
        )
        return RephraseResult(
            model=self.model,
            system_prompt=self.system_prompt,
            temperature=self.temperature,
            input=prompt,
            output=content.strip(),
            cache_hit=hit,
        )
