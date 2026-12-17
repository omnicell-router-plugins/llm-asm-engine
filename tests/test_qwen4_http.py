import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import unittest
import urllib.request

THINK_O, THINK_C = '<think' + '>', '</think' + '>'
PREFIX = '<|im_start|>assistant\n' + THINK_O + THINK_C

spec = importlib.util.spec_from_file_location('adapter', Path(__file__).resolve().parents[1] / 'llm-asm-http.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class Native(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get('Content-Length', '0')))
        body = json.loads(raw)
        self.server.received.append((self.path, body))
        if self.path != '/v1/completions':
            self.send_response(404)
            self.end_headers()
            return
        text = self.server.reply
        model = body.get('model')
        if body.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            for piece in self.server.chunks or [text]:
                frame = {'id': 'cmpl-1', 'object': 'text_completion', 'created': 111, 'model': model,
                         'choices': [{'text': piece, 'finish_reason': None}]}
                self.wfile.write(('data: ' + json.dumps(frame) + '\n\n').encode())
            final = {'id': 'cmpl-1', 'object': 'text_completion', 'created': 111, 'model': model,
                     'choices': [{'text': '', 'finish_reason': 'stop'}],
                     'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5}}
            self.wfile.write(('data: ' + json.dumps(final) + '\n\ndata: [DONE]\n\n').encode())
            self.wfile.flush()
            return
        frame = {'id': 'cmpl-1', 'object': 'text_completion', 'created': 111, 'model': model,
                 'choices': [{'text': text, 'finish_reason': 'stop'}],
                 'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5}}
        data = json.dumps(frame).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Qwen4HttpTests(unittest.TestCase):
    def setUp(self):
        self.native = ThreadingHTTPServer(('127.0.0.1', 0), Native)
        self.native.received = []
        self.native.reply = ''
        self.native.chunks = None
        self.bridge = ThreadingHTTPServer(('127.0.0.1', 0), adapter.Handler)
        self.bridge.upstream_port = self.native.server_port
        self.bridge.tool_format = 'qwen4'
        self.bridge.default_temperature = 0
        for server in (self.native, self.bridge):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.tool = {
            'type': 'function',
            'function': {
                'name': 'calculate',
                'description': '计算',
                'parameters': {'type': 'object', 'properties': {'a': {'type': 'integer'}}, 'required': ['a']},
            },
        }

    def tearDown(self):
        for server in (self.bridge, self.native):
            server.shutdown()
            server.server_close()

    def url(self, path):
        return f'http://127.0.0.1:{self.bridge.server_port}{path}'

    def post(self, body):
        request = urllib.request.Request(self.url('/v1/chat/completions'), data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        return self.opener.open(request, timeout=5)

    def test_capabilities_endpoint_reports_qwen4_dialect(self):
        with self.opener.open(self.url('/ocr-llm-asm/capabilities'), timeout=5) as response:
            self.assertEqual(json.load(response), {'functionTools': True, 'format': 'qwen4', 'strict': False, 'defaultTemperature': 0, 'templateSource': 'builtin'})

    def test_buffered_tool_call_round_trip_uses_exact_qwen4_prompt(self):
        self.native.reply = ('<tool_call>\n<function=calculate>\n<parameter=a>\n17\n</parameter>\n'
                             '</function>\n</tool_call>')
        body = {'model': 'local/qwen4', 'stream': False, 'tools': [self.tool],
                'messages': [{'role': 'system', 'content': 'SYS'}, {'role': 'user', 'content': 'Compute'}]}
        with self.post(body) as response:
            value = json.load(response)
        path, upstream = self.native.received[-1]
        self.assertEqual(path, '/v1/completions')
        self.assertEqual(upstream['temperature'], 0)
        self.assertEqual(upstream['max_tokens'], 2048)
        prompt = upstream['prompt']
        self.assertTrue(prompt.startswith('<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\n'))
        self.assertIn('If you choose to call a function, use exactly this format:', prompt)
        self.assertLess(prompt.index('SYS'), prompt.index('Compute'))
        self.assertTrue(prompt.endswith(PREFIX))
        self.assertEqual(value['object'], 'chat.completion')
        choice = value['choices'][0]
        self.assertEqual(choice['finish_reason'], 'tool_calls')
        self.assertIsNone(choice['message']['content'])
        call = choice['message']['tool_calls'][0]
        self.assertEqual(call['type'], 'function')
        self.assertEqual(call['function']['name'], 'calculate')
        self.assertEqual(json.loads(call['function']['arguments']), {'a': 17})

    def test_streaming_tool_call_with_history_round_trip(self):
        markup = ('<tool_call>\n<function=calculate>\n<parameter=a>\n17\n</parameter>\n'
                  '</function>\n</tool_call>')
        self.native.reply = markup
        self.native.chunks = [markup[:7], markup[7:25], markup[25:]]
        body = {
            'model': 'local/qwen4', 'stream': True, 'tools': [self.tool],
            'messages': [
                {'role': 'user', 'content': 'Compute'},
                {'role': 'assistant', 'content': 'Working', 'tool_calls': [
                    {'id': 'c1', 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{"a":1}'}},
                ]},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': '1'},
            ],
        }
        with self.post(body) as response:
            raw = response.read().decode()
        _, upstream = self.native.received[-1]
        prompt = upstream['prompt']
        self.assertTrue(upstream['stream'])
        self.assertIn('<|im_start|>assistant\n' + THINK_O + THINK_C + 'Working<tool_call>\n<function=calculate>', prompt)
        self.assertIn('<|im_start|>tool\n1\n<|im_end|>', prompt)
        self.assertNotIn('<tool_response>', prompt)
        self.assertTrue(prompt.endswith(PREFIX))
        events = []
        for line in raw.splitlines():
            if line.startswith('data: '):
                payload = line[6:]
                if payload != '[DONE]':
                    events.append(json.loads(payload))
        self.assertTrue(events)
        calls = [item for event in events for choice in event.get('choices', [])
                 for item in (choice.get('delta', {}).get('tool_calls') or [])]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['type'], 'function')
        self.assertEqual(calls[0]['function']['name'], 'calculate')
        self.assertEqual(json.loads(calls[0]['function']['arguments']), {'a': 17})
        content = ''.join(choice.get('delta', {}).get('content') or ''
                          for event in events for choice in event.get('choices', []))
        self.assertEqual(content, '')
        self.assertEqual([choice['finish_reason'] for event in events for choice in event.get('choices', [])
                          if choice.get('finish_reason')], ['tool_calls'])
        self.assertTrue(raw.rstrip().endswith('data: [DONE]'))

    def test_unknown_tools_are_refused_before_upstream_on_qwen4(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post({'model': 'local/qwen4', 'stream': False, 'tools': [self.tool],
                       'messages': [{'role': 'tool', 'tool_call_id': 'missing', 'content': 'x'}]})
        self.assertEqual(error.exception.code, 400)
        value = json.loads(error.exception.read())
        self.assertEqual(value['error']['code'], 'unsupported_parameter')
        self.assertEqual(self.native.received, [])


if __name__ == '__main__':
    unittest.main()
