from __future__ import annotations

from openai import OpenAI


class DeepSeekClient:
    def __init__(self, api_key: str, model: str = "deepseek-chat") -> None:
        self.model = model
        self._client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
        )

    def complete(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or ""
