from uuid import uuid4
from contextvars import ContextVar

request_id_ctx = ContextVar(
    "request_id",
    default=None
)

def generate_request_id():
    request_id = str(uuid4())
    request_id_ctx.set(request_id)
    return request_id

def get_request_id():
    return request_id_ctx.get()
