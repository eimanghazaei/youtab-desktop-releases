from .base import BaseProvider

class YoutabProvider(BaseProvider):

    async def chat(self, message: str):
        return {
            "provider": "youtab",
            "message": f"Youtab Core processed: {message}"
        }
