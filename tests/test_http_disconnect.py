"""Client-loss abort: when the downstream client leaves while the engine is
still thinking (long prefill, buffered request, or before the first token),
the adapter must drop its upstream exchange immediately instead of waiting
for a write to fail or for generation to finish."""
import importlib.util
import json
from pathlib import Path
import select
import socket
import threading
import time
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


class HoldingNative(adapter.BaseHTTPRequestHandler):
    """Holds a POST open like a long prefill until the peer (the adapter) hangs
    up, then records that the disconnect reached the engine. Releases on the
    test's signal to answer a healthy client with a minimal SSE stream."""

    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass

    def do_POST(self):
        length = int(self.headers.get('Content-Length', '0'))
        self.rfile.read(length)
        server = self.server
        server.started.set()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if server.release.is_set():
                break
            readable, _, errored = select.select([self.connection], [], [self.connection], 0.05)
            if errored:
                server.peer_left.set()
                self.close_connection = True
                return
            if readable:
                try:
                    data = self.connection.recv(1, socket.MSG_PEEK)
                except OSError:
                    data = b''
                if not data:
                    server.peer_left.set()
                    self.close_connection = True
                    return
                break
        else:
            server.peer_left.set()
            self.close_connection = True
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True
        for piece in ('hello', ' ', 'world'):
            frame = {'id': 'cmpl-1', 'object': 'text_completion', 'created': 111,
                     'model': 'local/m', 'choices': [{'text': piece, 'finish_reason': None}]}
            self.wfile.write(('data: ' + json.dumps(frame) + '\n\n').encode())
        final = {'id': 'cmpl-1', 'object': 'text_completion', 'created': 111,
                 'model': 'local/m', 'choices': [{'text': '', 'finish_reason': 'stop'}]}
        self.wfile.write(('data: ' + json.dumps(final) + '\n\ndata: [DONE]\n\n').encode())
        self.wfile.flush()


class DisconnectAbortTests(unittest.TestCase):
    def setUp(self):
        self.native = adapter.ThreadingHTTPServer(('127.0.0.1', 0), HoldingNative)
        self.native.started = threading.Event()
        self.native.release = threading.Event()
        self.native.peer_left = threading.Event()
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

    def _abandon(self, body):
        payload = json.dumps(body).encode()
        head = (
            'POST /v1/chat/completions HTTP/1.1\r\n'
            'Host: 127.0.0.1\r\n'
            'Content-Type: application/json\r\n'
            'Content-Length: %d\r\n'
            'Connection: close\r\n\r\n' % len(payload)
        ).encode()
        client = socket.create_connection(('127.0.0.1', self.bridge.server_port), timeout=5)
        client.sendall(head + payload)
        self.assertTrue(self.native.started.wait(3), 'adapter never reached the engine')
        abandoned_at = time.monotonic()
        client.close()
        self.assertTrue(self.native.peer_left.wait(3), 'client disconnect did not reach the engine')
        return time.monotonic() - abandoned_at

    def test_disconnect_during_stream_prefill_aborts_upstream(self):
        elapsed = self._abandon({
            'model': 'local/m', 'stream': True,
            'messages': [{'role': 'user', 'content': 'hi'}],
        })
        self.assertLess(elapsed, 2.0)

    def test_disconnect_during_tool_stream_prefill_aborts_upstream(self):
        elapsed = self._abandon({
            'model': 'local/m', 'stream': True, 'tools': [TOOL],
            'messages': [{'role': 'user', 'content': 'hi'}],
        })
        self.assertLess(elapsed, 2.0)

    def test_disconnect_during_buffered_tool_request_aborts_upstream(self):
        elapsed = self._abandon({
            'model': 'local/m', 'stream': False, 'tools': [TOOL],
            'messages': [{'role': 'user', 'content': 'hi'}],
        })
        self.assertLess(elapsed, 2.0)

    def test_connected_client_is_never_aborted_while_waiting(self):
        payload = json.dumps({
            'model': 'local/m', 'stream': True, 'tools': [TOOL],
            'messages': [{'role': 'user', 'content': 'hi'}],
        }).encode()
        client = socket.create_connection(('127.0.0.1', self.bridge.server_port), timeout=5)
        try:
            client.sendall((
                'POST /v1/chat/completions HTTP/1.1\r\n'
                'Host: 127.0.0.1\r\n'
                'Content-Type: application/json\r\n'
                'Content-Length: %d\r\n'
                'Connection: close\r\n\r\n' % len(payload)
            ).encode() + payload)
            self.assertTrue(self.native.started.wait(3), 'adapter never reached the engine')
            time.sleep(0.4)  # several monitor ticks while nothing is written
            self.assertFalse(self.native.peer_left.is_set())
            self.native.release.set()
            chunks = []
            while True:
                chunk = client.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
            raw = b''.join(chunks)
            self.assertTrue(raw.startswith(b'HTTP/1.1 200'))
            text = raw.decode()
            for piece in ('hello', ' ', 'world'):
                self.assertIn(piece, text)
            self.assertIn('"finish_reason":"stop"', text)
            self.assertIn('data: [DONE]', text)
        finally:
            client.close()


if __name__ == '__main__':
    unittest.main()
