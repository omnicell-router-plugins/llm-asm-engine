import importlib.util
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest
import urllib.request
import urllib.error
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('adapter', Path(__file__).resolve().parents[1] / 'llm-asm-http.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)

class Native(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.last_body = body
        if self.path.endswith('/chat/completions'):
            self.send_response(503); self.end_headers(); self.wfile.write(b'not ready'); return
        self.send_response(200)
        self.send_header('Connection', 'close'); self.end_headers()
        frame = {'id':'test','created':1,'model':'m','choices':[{'text':'hello','finish_reason':None}]}
        self.wfile.write(('data: '+json.dumps(frame)+'\n\n').encode())
        if 'complete' in body['messages'][0]['content'] if 'messages' in body else 'complete' in body['prompt']:
            frame['choices']=[{'text':'','finish_reason':'stop'}]
            self.wfile.write(('data: '+json.dumps(frame)+'\n\ndata: [DONE]\n\n').encode())
        self.close_connection=True

class HttpTests(unittest.TestCase):
    def test_temperature_policy_reaches_text_and_tool_upstreams(self):
        for use_tools in [False,True]:
            for temperature in [None,0.7]:
                body={'messages':[{'role':'user','content':'complete'}],'stream':True}
                if use_tools: body['tools']=[{'type':'function','function':{'name':'f'}}]
                if temperature is not None:body['temperature']=temperature
                try:
                    with self.request(body) as response:response.read()
                except urllib.error.HTTPError as error:
                    self.assertEqual(error.code,502)
                    error.read()
                self.assertEqual(self.native.last_body['temperature'],0 if temperature is None else temperature)
    def setUp(self):
        self.native=ThreadingHTTPServer(('127.0.0.1',0),Native)
        self.bridge=ThreadingHTTPServer(('127.0.0.1',0),adapter.Handler)
        self.bridge.upstream_port=self.native.server_port
        for server in (self.native,self.bridge): threading.Thread(target=server.serve_forever,daemon=True).start()
    def tearDown(self):
        for server in (self.bridge,self.native): server.shutdown(); server.server_close()
    def request(self, body):
        req=urllib.request.Request(f'http://127.0.0.1:{self.bridge.server_port}/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=3)
    def test_truncated_stream_is_not_success(self):
        body={'messages':[{'role':'user','content':'broken'}],'tools':[{'type':'function','function':{'name':'f'}}],'stream':True}
        with self.request(body) as response: value=response.read().decode()
        self.assertIn('engine_error',value)
        self.assertIn('terminal events',value)
        self.assertNotIn('"finish_reason":"stop"',value)
    def test_loopback_ignores_proxy_and_native_errors_are_not_a_second_response(self):
        with patch.dict('os.environ',{'http_proxy':'http://127.0.0.1:1','HTTP_PROXY':'http://127.0.0.1:1','NO_PROXY':'127.0.0.1'}):
            with self.assertRaises(urllib.error.HTTPError) as error:
                self.request({'messages':[{'role':'user','content':'plain'}]})
            self.assertEqual(error.exception.code,502)
            value=error.exception.read().decode()
            self.assertIn('Native engine HTTP 503',value)
            self.assertNotIn('HTTP/1.1',value)

if __name__=='__main__': unittest.main()
