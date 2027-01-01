"""Explicit local transport selection; never edits Runtime/user configuration."""
import argparse
import asyncio
import os
from .backend import Backend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("transport", choices=["mcp", "http"])
    parser.add_argument("--port", type=int, default=8020)
    args = parser.parse_args()
    backend = Backend(os.environ.get("SIMORGH_GATEWAY_URL", "http://127.0.0.1:8000"))
    if args.transport == "mcp":
        from .mcp_server import build_server
        async def serve():
            try:
                await build_server(backend).run_stdio_async()
            finally:
                await backend.close()
        asyncio.run(serve())
    else:
        import uvicorn
        from .http_api import create_app
        uvicorn.run(create_app(backend), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
