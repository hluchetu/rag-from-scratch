from __future__ import annotations

import anthropic


class AnthropicClient:
    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6") -> None:
        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key)

    def complete(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
