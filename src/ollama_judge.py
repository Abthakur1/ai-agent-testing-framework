from deepeval.models import DeepEvalBaseLLM
import requests


class OllamaJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str = "qwen2.5:7b", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()

    def load_model(self):
        return self

    def generate(self, prompt: str) -> str:
        response = self._session.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=120
        )

        response.raise_for_status()

        data = response.json()
        if not isinstance(data.get("response"), str):
            raise RuntimeError("Ollama returned a response without generated text")
        return data["response"]

    async def a_generate(self, prompt: str) -> str:
        import asyncio

        return await asyncio.to_thread(self.generate, prompt)

    def get_model_name(self):
        return self.model_name