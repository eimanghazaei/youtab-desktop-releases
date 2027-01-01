from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.apikeys.dependencies import require_api_key
from app.apikeys.permissions import require_scope

from app.streaming.service import fake_token_stream

router = APIRouter(
    prefix="/v1/stream",
    tags=["streaming"]
)

@router.post("/chat")
async def stream_chat(
    body: dict,
    api_key=Depends(require_api_key)
):

    require_scope(
        api_key,
        "chat:write"
    )

    message = body.get(
        "message",
        ""
    )

    generator = fake_token_stream(message)

    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )
