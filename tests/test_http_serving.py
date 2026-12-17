"""Transport-level serving checks: burst backlog, keep-alive reuse on relays
and concurrent streaming through the adapter server."""
import http.client
import importlib.util
import json
from pathlib import Path
import socket
import threading
import unittest

PLUGIN = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('adapter', PLUGIN / 'llm-asm-http.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)

TOOL = {
    'type': 'function',
    'function': {
        'name': 'calculate',
        'description': '计算',
        'parameters': {'type': 'object', 'properties': {'a': {'type': 'integer'}}},
    },
}


class Native(adapter.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.server.gets += 1
        data = json.dumps({'status': 'ok', 'path': self.path}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))))
        self.server.received.append(body)
        barrier = getattr(self.server, 'barrier', None)
        if barrier is not None:
            try:
                barrier.wait(timeout=5)
            except threading.BrokenBarrierError:
                self.send_response(503)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True
        for piece in ('hello', ' ', 'world'):
            frame = {'id': 'cmpl-1', 'object': 'text_completion', 'created': 111, 'model': body.get('model'),
                     'choices': [{'text': piece, 'finish_reason': None}]}
            self.wfile.write(('data: ' + json.dumps(frame) + '\n\n').encode())
        final = {'id': 'cmpl-1', 'object': 'text_completion', 'created': 111, 'model': body.get('model'),
                 'choices': [{'text': '', 'finish_reason': 'stop'}]}
        self.wfile.write(('data: ' + json.dumps(final) + '\n\ndata: [DONE]\n\n').encode())
        self.wfile.flush()


class ServingTests(unittest.TestCase):
    def setUp(self):
        self.native = adapter.ThreadingHTTPServer(('127.0.0.1', 0), Native)
        self.native.gets = 0
        self.native.received = []
        self.bridge = adapter.AdapterServer(('127.0.0.1', 0), adapter.Handler)
        self.bridge.upstream_port = self.native.server_port
        self.bridge.tool_format = 'qwen3'
        self.bridge.dialect = adapter.tool_adapter('qwen3')
        self.bridge.default_temperature = 0
        for server in (self.native, self.bridge):
            threading.Thread(target=server.serve_forever, daemon=True).start()

    def tearDown(self):
        for server in (self.bridge, self.native):
            server.shutdown()
            server.server_close()

    def test_adapter_server_keeps_accept_bursts_in_the_kernel_queue(self):
        self.assertTrue(self.bridge.daemon_threads)
        self.assertGreaterEqual(self.bridge.request_queue_size, 128)

    def test_length_delimited_relay_reuses_the_client_connection(self):
        connection = http.client.HTTPConnection('127.0.0.1', self.bridge.server_port, timeout=5)
        try:
            for path in ('/health', '/v1/models'):
                connection.request('GET', path)
                response = connection.getresponse()
                value = json.loads(response.read())
                self.assertEqual(response.status, 200)
                self.assertEqual(value['path'], path)
                self.assertFalse(response.will_close)
            self.assertEqual(self.native.gets, 2)
        finally:
            connection.close()

    def test_oversized_body_is_refused_and_closes_the_connection(self):
        # The body is rejected from Content-Length alone, before reading it:
        # keeping the connection alive would parse the unread body as the next
        # request. One 400 response and EOF is the only correct outcome.
        with socket.create_connection(('127.0.0.1', self.bridge.server_port), timeout=5) as sock:
            sock.sendall(
                b'POST /v1/chat/completions HTTP/1.1\r\n'
                b'Host: 127.0.0.1\r\n'
                b'Content-Type: application/json\r\n'
                b'Content-Length: 70000\r\n\r\n'
                b'{"messages":[]}'
            )
            data = b''
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        self.assertEqual(data.count(b'HTTP/1.1'), 1, data)
        self.assertTrue(data.startswith(b'HTTP/1.1 400'), data)
        self.assertIn(b'Connection: close', data)
        self.assertIn(b'unsupported_parameter', data)

    def test_close_delimited_stream_relay_still_closes(self):
        connection = http.client.HTTPConnection('127.0.0.1', self.bridge.server_port, timeout=5)
        try:
            connection.request('POST', '/v1/chat/completions', body=json.dumps({
                'model': 'local/m', 'stream': True, 'messages': [{'role': 'user', 'content': 'hi'}],
            }), headers={'Content-Type': 'application/json'})
            response = connection.getresponse()
            body = response.read()
            self.assertEqual(response.status, 200)
            self.assertIn(b'"hello"', body)
            self.assertIn(b'[DONE]', body)
            self.assertTrue(response.will_close)
        finally:
            connection.close()

    def test_concurrent_tool_streams_reach_the_native_engine_together(self):
        count = 8
        self.native.barrier = threading.Barrier(count)
        results = [None] * count
        errors = []

        def worker(index):
            try:
                connection = http.client.HTTPConnection('127.0.0.1', self.bridge.server_port, timeout=10)
                try:
                    payload = json.dumps({
                        'model': 'local/m', 'stream': True, 'tools': [TOOL],
                        'messages': [{'role': 'user', 'content': 'hi %d' % index}],
                    })
                    connection.request('POST', '/v1/chat/completions', body=payload,
                                       headers={'Content-Type': 'application/json'})
                    response = connection.getresponse()
                    results[index] = (response.status, response.read())
                finally:
                    connection.close()
            except Exception as error:  # pragma: no cover - surfaced below
                errors.append(error)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
        self.assertEqual(errors, [])
        self.assertEqual(len(self.native.received), count)
        for status, raw in results:
            self.assertEqual(status, 200)
            text = raw.decode()
            for piece in ('hello', ' ', 'world'):
                self.assertIn(piece, text)
            self.assertIn('"finish_reason":"stop"', text)
            self.assertIn('data: [DONE]', text)


if __name__ == '__main__':
    unittest.main()
