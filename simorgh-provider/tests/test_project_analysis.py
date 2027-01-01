import asyncio
import json

import httpx
from fastapi.testclient import TestClient
from simorgh_provider.backend import Backend
from simorgh_provider.http_api import create_app
from simorgh_provider.mcp_server import build_server


def test_rest_preserves_source_operation_auth_and_refusal():
    seen = []
    def handler(request):
        seen.append((request.url.path, request.headers['Authorization'], json.loads(request.content)))
        return httpx.Response(503, json={'detail': 'project_analysis_backend_unavailable'})
    backend = Backend('http://owned.test', transport=httpx.MockTransport(handler))
    with TestClient(create_app(backend)) as client:
        result = client.post('/v1/project-analysis', json={'file_id': 'owned', 'operation': 'scan_project'},
                             headers={'Authorization': 'Bearer fixture'})
    assert result.status_code == 503
    assert seen == [('/v1/project-analysis', 'Bearer fixture', {'file_id': 'owned', 'operation': 'scan_project'})]


def test_mcp_source_tools_have_no_path_or_model_arguments():
    backend = Backend('http://owned.test', transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    server = build_server(backend)
    async def check():
        try:
            listed = {tool.name: tool for tool in await server.list_tools()}
            for name in ('scan_project', 'detect_languages', 'analyze_deps', 'understand_project'):
                assert set(listed[name].inputSchema['properties']) == {'file_id'}
                assert len(listed[name].description) > 60
        finally:
            await backend.close()
    asyncio.run(check())
