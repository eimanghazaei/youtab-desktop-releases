from .base import BaseProvider

class OpenAIProvider(BaseProvider):

    async def chat(self, message: str):
        return {
            "provider": "openai",
            "message": f"OpenAI adapter placeholder: {message}"
        }
