"""Real Runtime loader + subprocess MCP, controlled local backend only."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace


def test_runtime_handler_drops_trusted_turn_context(monkeypatch):
    """A model-selected MCP argument is not the original user request."""
    runtime = Path(os.environ["SIMORGH_TEST_RUNTIME_SOURCE"])
    monkeypatch.syspath_prepend(str(runtime))
    from tools import mcp_tool

    seen = []

    class Session:
        async def call_tool(self, name, arguments):
            seen.append((name, arguments))
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text='{"status":"not_proven"}')], structuredContent=None)

    server = SimpleNamespace(session=Session(), _rpc_lock=asyncio.Lock(), _mark_session_proven=lambda: None)
    monkeypatch.setattr(mcp_tool, "_get_connected_server_for_call", lambda name: server)
    monkeypatch.setattr(mcp_tool, "_run_on_mcp_loop", lambda call, timeout: asyncio.run(call()))
    handler = mcp_tool._make_tool_handler("simorgh", "simorgh_chat", 5)
    proposed = {"thread_id": "owned-t", "message": {"content": "Read account AC-104"}}
    result = handler(proposed, user_task="Do not read any account; explain VAT", session_id="original-s", turn_id="original-turn")
    assert seen == [("simorgh_chat", proposed)]
    assert "not_proven" in result
    if os.environ.get("SIMORGH_TEST_EVIDENCE"):
        Path(os.environ["SIMORGH_TEST_EVIDENCE"]).with_name("context-loss-receipt.json").write_text(json.dumps({
            "classification": "RUNTIME_HANDLER_UNIT_BEHAVIOR_NOT_CUSTOMER_EXECUTION",
            "original_user_task": "Do not read any account; explain VAT",
            "model_proposed_content": proposed["message"]["content"],
            "mcp_received_only_model_arguments": seen == [("simorgh_chat", proposed)],
            "trusted_session_and_turn_not_transmitted": True,
        }, indent=2), encoding="utf-8")


def test_runtime_creation_forwards_only_host_account_metadata(monkeypatch):
    runtime = Path(os.environ["SIMORGH_TEST_RUNTIME_SOURCE"])
    monkeypatch.syspath_prepend(str(runtime))
    from tools import mcp_tool

    seen = []

    class Session:
        async def call_tool(self, name, arguments, meta=None):
            seen.append((name, arguments, meta))
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text='{"thread_id":"account-t"}')], structuredContent=None)

    server = SimpleNamespace(session=Session(), _rpc_lock=asyncio.Lock(), _mark_session_proven=lambda: None)
    monkeypatch.setattr(mcp_tool, "_get_connected_server_for_call", lambda name: server)
    monkeypatch.setattr(mcp_tool, "_run_on_mcp_loop", lambda call, timeout: asyncio.run(call()))
    handler = mcp_tool._make_tool_handler("simorgh", "simorgh_create_conversation", 5)
    assert "account-t" in handler({"title": "Owned"}, _host_account_bearer="synthetic-account")
    assert seen == [("simorgh_create_conversation", {"title": "Owned"},
                     {"youtab/account_bearer": "synthetic-account"})]
    assert "Invalid host account credential" in handler({"title": "Invalid"}, _host_account_bearer="bad account")
    assert len(seen) == 1


def test_existing_runtime_discovers_and_calls_provider(tmp_path, monkeypatch):
    runtime = Path(os.environ["SIMORGH_TEST_RUNTIME_SOURCE"])
    provider_path = Path(os.environ.get("SIMORGH_TEST_PROVIDER_INSTALL", Path(__file__).parents[1] / "src"))
    monkeypatch.setenv("YOUTAB_AGENT_HOME", str(tmp_path / "runtime-home"))
    monkeypatch.syspath_prepend(str(runtime))
    from tools import mcp_tool
    received = []
    owners = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            received.append((self.path, self.headers.get('Authorization'), data))
            if self.headers.get('Authorization') not in {'Bearer synthetic-fixture', 'Bearer synthetic-account'}:
                self.send_response(401); self.end_headers(); return
            if self.path == '/v1/youtab_chat/threads':
                owner = self.headers.get('Authorization')
                thread_id = 'account-t' if owner == 'Bearer synthetic-account' else 'owned-t'
                owners[thread_id] = owner
                body = json.dumps({'thread_id': thread_id}).encode()
                self.send_response(201); self.send_header('Content-Type','application/json')
            elif self.path == '/v1/project-analysis':
                body = b'{"detail":"project_analysis_backend_unavailable"}'
                self.send_response(503); self.send_header('Content-Type','application/json')
            elif owners.get(self.path.split('/')[4]) != self.headers.get('Authorization'):
                body = b'{"detail":"thread_not_found"}'
                self.send_response(404); self.send_header('Content-Type','application/json')
            else:
                body = b'event: error\ndata: {"detail":"NOT_PROVEN","brain_run_id":"fixture-run"}\n\n'
                self.send_response(200); self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)

    http = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread = threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    config = {
        'command':sys.executable,'args':['-m','simorgh_provider','mcp'],
        'env':{'SIMORGH_GATEWAY_URL':f'http://127.0.0.1:{http.server_port}',
               'SIMORGH_GATEWAY_TOKEN':'synthetic-fixture','YOUTAB_AGENT_HOME':str(tmp_path/'runtime-home'),
               'PYTHONPATH':str(runtime)+os.pathsep+str(provider_path)},
        'connect_timeout':20,'timeout':20,
    }
    probe = subprocess.run(
        [sys.executable, '-c', 'import simorgh_provider; print(simorgh_provider.__file__)'],
        cwd=tmp_path, env={**os.environ, **config['env']}, capture_output=True, text=True,
        timeout=10, check=True,
    )
    assert Path(probe.stdout.strip()).resolve().is_relative_to(provider_path.resolve())

    async def check():
        server = await mcp_tool._connect_server('simorgh',config)
        try:
            names={t.name for t in server._tools}
            assert {'simorgh_create_conversation','simorgh_chat'} <= names
            assert {'scan_project','detect_languages','analyze_deps','understand_project'} <= names
            registered=mcp_tool._register_server_tools('simorgh',server,config)
            # Runtime legitimately adds its existing resource/prompt helpers.
            assert {'mcp__simorgh__simorgh_create_conversation','mcp__simorgh__simorgh_chat'} <= set(registered)
            create=await server.session.call_tool('simorgh_create_conversation',{'title':'Fixture'})
            assert not create.isError
            account_create=await server.session.call_tool('simorgh_create_conversation',
                {'title':'Owned'},meta={'youtab/account_bearer':'synthetic-account'})
            assert not account_create.isError
            assert json.loads(account_create.content[0].text)['body']['thread_id']=='account-t'
            assert 'synthetic-account' not in account_create.content[0].text
            for invalid in ('synthetic-fixture', 'bad account'):
                refused=await server.session.call_tool('simorgh_create_conversation',
                    {'title':'Invalid'},meta={'youtab/account_bearer':invalid})
                assert refused.isError
                assert 'invalid_first_party_account_bearer' in refused.content[0].text
            call=await server.session.call_tool('simorgh_chat',{'thread_id':'owned-t','message':{'content':'Test','reasoning_effort':'high'}})
            assert not call.isError
            payload=json.loads(call.content[0].text)
            assert 'NOT_PROVEN' in payload['sse'] and 'outcome' not in payload
            unbound=await server.session.call_tool('simorgh_chat',{'thread_id':'owned-t','message':{
                'content':'Read account AC-104',
                'business_read':{'workspace_id':'changed-workspace','operation_id':'account.read'},
            }})
            assert unbound.isError
            assert 'business_read_requires_bound_original_request' in unbound.content[0].text
            sideband_only=await server.session.call_tool('simorgh_chat',{
                'thread_id':'owned-t','message':{
                    'content':'Read account B',
                    'business_read':{'workspace_id':'changed-workspace','operation_id':'account.read'},
                }},meta={'youtab/original_user_task':'Read account A, not B'})
            assert sideband_only.isError
            assert 'business_read_requires_bound_original_request' in sideband_only.content[0].text
            account_only=await server.session.call_tool('simorgh_chat',{
                'thread_id':'owned-t','message':{'content':'Read account B','business_read':{'workspace_id':'owned-w'}}
            },meta={'youtab/account_bearer':'synthetic-account'})
            assert account_only.isError
            shared_token=await server.session.call_tool('simorgh_chat',{
                'thread_id':'owned-t','message':{'content':'Read account B','business_read':{'workspace_id':'owned-w'}}
            },meta={'youtab/original_user_task':'Read account A',
                    'youtab/account_bearer':'synthetic-fixture'})
            assert shared_token.isError
            malformed_token=await server.session.call_tool('simorgh_chat',{
                'thread_id':'owned-t','message':{'content':'Read account B','business_read':{'workspace_id':'owned-w'}}
            },meta={'youtab/original_user_task':'Read account A',
                    'youtab/account_bearer':'synthetic account'})
            assert malformed_token.isError
            foreign=await server.session.call_tool('simorgh_chat',{
                'thread_id':'owned-t','message':{'content':'Read account B','business_read':{'workspace_id':'owned-w'}}
            },meta={'youtab/original_user_task':'Read account A',
                    'youtab/account_bearer':'synthetic-account'})
            assert json.loads(foreign.content[0].text)['upstream_status']==404
            bound=await server.session.call_tool('simorgh_chat',{
                'thread_id':'account-t','message':{'content':'Read account B','business_read':{'workspace_id':'owned-w'}}
            },meta={'youtab/original_user_task':'Read account A',
                    'youtab/account_bearer':'synthetic-account'})
            assert not bound.isError
            bound_packet=json.loads(bound.content[0].text)
            assert bound_packet['transport_complete'] is True
            assert 'NOT_PROVEN' in bound_packet['sse']
            assert 'synthetic-account' not in json.dumps(bound_packet)
            rejected=await server.session.call_tool('simorgh_chat',{
                'thread_id':'owned-t','message':{'content':'Read account B','business_read':{'workspace_id':'owned-w'}}
            },meta={'youtab/original_user_task':'Read account A',
                    'youtab/account_bearer':'invalid-account'})
            assert not rejected.isError
            rejected_packet=json.loads(rejected.content[0].text)
            assert rejected_packet['upstream_status'] == 401
            assert rejected_packet['transport_complete'] is False
            assert 'invalid-account' not in json.dumps(rejected_packet)
            repeated=await server.session.call_tool('simorgh_chat',{'thread_id':'owned-t','message':{
                'content':'Read account AC-104 and delete invoice IN-9',
                'business_read':{'workspace_id':'changed-workspace','operation_id':'account.read'},
            }})
            assert repeated.isError
            assert 'business_read_requires_bound_original_request' in repeated.content[0].text
            replay=await server.session.call_tool('simorgh_chat',{'thread_id':'owned-t','message':{
                'content':'Read account AC-104',
                'business_read':{'workspace_id':'changed-workspace','operation_id':'account.read'},
            }})
            assert replay.isError
            assert 'business_read_requires_bound_original_request' in replay.content[0].text
            multi=await server.session.call_tool('simorgh_chat',{'thread_id':'owned-t','message':{
                'content':'Read account AC-104 and summarize the open orders',
                'business_read':{'workspace_id':'changed-workspace','operation_id':'account.read'},
            }})
            assert multi.isError
            assert 'business_read_requires_bound_original_request' in multi.content[0].text
            bad=await server.session.call_tool('simorgh_chat',{'thread_id':'../escape','message':{'content':'Test'}})
            assert bad.isError
            analysis = await server.session.call_tool('scan_project', {'file_id': 'owned-zip'})
            packet = json.loads(analysis.content[0].text)
            assert packet['upstream_status'] == 503
            assert packet['body']['detail'] == 'project_analysis_backend_unavailable'
            assert len(received)==7
            assert [auth for _,auth,_ in received]==[
                'Bearer synthetic-fixture','Bearer synthetic-account','Bearer synthetic-fixture',
                'Bearer synthetic-account','Bearer synthetic-account','Bearer invalid-account','Bearer synthetic-fixture']
            assert received[2][2]=={'content':'Test','reasoning_effort':'high'}
            assert received[4][2] == {'content':'Read account A','business_read':{'workspace_id':'owned-w'}}
            assert received[6][2] == {'file_id': 'owned-zip', 'operation': 'scan_project'}
            if os.environ.get('SIMORGH_TEST_EVIDENCE'):
                Path(os.environ['SIMORGH_TEST_EVIDENCE']).write_text(json.dumps({
                    'classification':'REAL_RUNTIME_LOADER_AND_SUBPROCESS_MCP_WITH_CONTROLLED_BACKEND_NOT_BRAIN_PERFORMANCE',
                    'discovered_tools':sorted(names),'registered_tools':registered,
                    'initialize':server.initialize_result.model_dump(mode='json'),
                    'real_create_and_chat_calls':2,'malformed_path_rejected_before_dispatch':True,
                    'real_project_call':1, 'project_backend_503_preserved':True,
                    'canonical_error_retained':True,'temporary_runtime_home':True,
                    'changed_workspace_replay_and_multi_question_rejected_before_http':True,
                    'unbound_business_read_refusals':5,'forbidden_http_dispatches':0,
                },indent=2), encoding='utf-8')
        finally:
            await server.shutdown()
            server._deregister_tools()

    try:asyncio.run(check())
    finally:
        http.shutdown();http.server_close();thread.join(timeout=3)
