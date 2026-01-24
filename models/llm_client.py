import time

from typing import Optional, Tuple
from openai import OpenAI

from config.settings import settings


class LLMClient:
    def __init__(self) -> None:
        self.client = OpenAI(
            base_url=settings.MODEL_CONFIG["base_url"],
            api_key=settings.MODEL_CONFIG["api_key"],
        )
        self.model_name = settings.MODEL_CONFIG["model_name"]

    def generate_response(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_message: Optional[str] = None,
    ) -> str:
        messages = []
        if system_message:
            messages.append(
                {
                    "role": "system",
                    "content": system_message,
                }
            )
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature or settings.MODEL_CONFIG["temperature"],
            max_tokens=max_tokens or settings.MODEL_CONFIG["max_tokens"],
        )

        result = response.choices[0].message.content
        if not result:
            raise Exception("llm response is None")

        return result

    def timed_generate(self, prompt: str, **kwargs) -> Tuple[str, float]:
        start_time = time.time()
        response = self.generate_response(prompt, **kwargs)
        end_time = time.time()

        return response, end_time - start_time
