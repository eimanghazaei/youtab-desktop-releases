import asyncio
import json
import time

async def fake_token_stream(message: str):

    words = message.split()

    started = time.time()

    for idx, word in enumerate(words):

        payload = {
            "type": "token",
            "index": idx,
            "token": word,
            "done": False
        }

        yield f"data: {json.dumps(payload)}\n\n"

        await asyncio.sleep(0.08)

    ended = time.time()

    final_payload = {
        "type": "done",
        "done": True,
        "latency_ms": int(
            (ended - started) * 1000
        )
    }

    yield f"data: {json.dumps(final_payload)}\n\n"
