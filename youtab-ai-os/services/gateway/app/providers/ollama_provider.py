import httpx

OLLAMA_URL = "http://host.docker.internal:11434/api/generate"
OLLAMA_MODEL = "qwen2.5-coder:14b"

class OllamaProvider:

    async def chat(self, message: str):
        try:
            async with httpx.AsyncClient(timeout=300) as client:
                response = await client.post(
                    OLLAMA_URL,
                    json={
                        "model": OLLAMA_MODEL,
                        "prompt": message,
                        "stream": False
                    }
                )

            response.raise_for_status()
            data = response.json()

            return {
                "provider": "ollama",
                "model": OLLAMA_MODEL,
                "message": data.get("response", "")
            }

        except Exception as exc:
            return {
                "provider": "ollama",
                "model": OLLAMA_MODEL,
                "error": "ollama_runtime_error",
                "message": str(exc)
            }
