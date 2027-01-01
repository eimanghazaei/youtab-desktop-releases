"""Transparent named-wire conformance with controlled upstream, not Brain quality."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from simorgh_provider.backend import Backend
from simorgh_provider.http_api import create_app


@pytest.mark.parametrize('stream',[False,True])
def test_named_wire_preserves_all_native_fields(stream):
    body={'model':'simorgh','messages':[{'role':'developer','content':'Preserve this.'},
          {'role':'user','content':'Read only.'}], 'max_tokens':2048,'stream':stream,
          'tools':[{'type':'function','function':{'name':'read_owned','parameters':{'type':'object'}}}],
          'tool_choice':{'type':'function','function':{'name':'read_owned'}}, 'parallel_tool_calls':False}
    seen=[]
    packet={'id':'fixture','model':'simorgh','choices':[],'simorgh_result':{'verification':'not_proven'}}
    def upstream(request):
        seen.append(request)
        assert request.url.path=='/v1/chat/completions'
        assert request.headers['Authorization']=='Bearer fixture-only'
        assert json.loads(request.content)==body
        if stream:
            return httpx.Response(200,headers={'content-type':'text/event-stream'},
                content=b'data: '+json.dumps(packet).encode()+b'\n\ndata: [DONE]\n\n')
        return httpx.Response(200,json=packet)
    with TestClient(create_app(Backend('http://owned.test',transport=httpx.MockTransport(upstream)))) as client:
        response=client.post('/v1/chat/completions',json=body,headers={'Authorization':'Bearer fixture-only'})
        assert response.status_code==200 and len(seen)==1
        if stream: assert 'not_proven' in response.text and '[DONE]' in response.text
        else: assert response.json()==packet


def test_catalog_does_not_relabel_raw_engines():
    def upstream(request):
        assert request.url.path=='/v1/models'
        return httpx.Response(200,json={'object':'list','data':[{'id':'engine'}, {'id':'simorgh','object':'model'}]})
    with TestClient(create_app(Backend('http://owned.test',transport=httpx.MockTransport(upstream)))) as client:
        response=client.get('/v1/models',headers={'Authorization':'Bearer fixture-only'})
        assert response.json()['data']==[{'id':'simorgh','object':'model'}]


@pytest.mark.parametrize('body,status',[
    ({'model':'brain','messages':[]},404),
    ({'model':'simorgh','stream':'true','messages':[]},422),
])
def test_invalid_model_or_stream_never_dispatches(body,status):
    def forbidden(request): raise AssertionError('No upstream dispatch permitted')
    with TestClient(create_app(Backend('http://owned.test',transport=httpx.MockTransport(forbidden)))) as client:
        assert client.post('/v1/chat/completions',json=body,headers={'Authorization':'Bearer fixture-only'}).status_code==status


def test_inference_needs_caller_credential():
    def forbidden(request): raise AssertionError('No unauthenticated dispatch permitted')
    with TestClient(create_app(Backend('http://owned.test',transport=httpx.MockTransport(forbidden)))) as client:
        assert client.get('/v1/models').status_code==401
        assert client.post('/v1/chat/completions',json={'model':'simorgh','messages':[]}).status_code==401
