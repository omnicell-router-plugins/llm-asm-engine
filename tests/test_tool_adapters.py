"""Exhaustive adapter checks: every registered tool dialect renders, decodes
and advertises itself through the shared HTTP handler; unknown or tool-less
dialects fail closed before any upstream call."""
import importlib.util
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request

THINK_O, THINK_C = '<think' + '>', '</think' + '>'
PLUGIN = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location('adapter', PLUGIN / 'llm-asm-http.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)

TOOL = {
    'type': 'function',
    'function': {
        'name': 'calculate',
        'description': '计算',
        'parameters': {
            'type': 'object',
            'properties': {'a': {'type': 'integer'}},
            'required': ['a'],
        },
    },
}

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def message_body():
    return {
        'tools': [TOOL],
        'messages': [
            {'role': 'system', 'content': 'SYS'},
            {'role': 'user', 'content': 'U'},
            {'role': 'assistant', 'content': ' A ', 'tool_calls': [
                {'id': 'c1', 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{"a":1}'}},
            ]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'R'},
        ],
        'tool_choice': 'required',
        'parallel_tool_calls': False,
    }


class Native(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))))
        self.server.received.append((self.path, body))
        if self.path != '/v1/completions':
            self.send_response(404)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        frame = {
            'id': 'cmpl-1', 'object': 'text_completion', 'created': 111, 'model': body.get('model'),
            'choices': [{'text': self.server.reply, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
        }
        data = json.dumps(frame).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Bridge:
    def __init__(self, tool_format, reply=''):
        self.native = ThreadingHTTPServer(('127.0.0.1', 0), Native)
        self.native.received = []
        self.native.reply = reply
        self.bridge = ThreadingHTTPServer(('127.0.0.1', 0), adapter.Handler)
        self.bridge.upstream_port = self.native.server_port
        self.bridge.tool_format = tool_format
        self.bridge.default_temperature = 0
        for server in (self.native, self.bridge):
            threading.Thread(target=server.serve_forever, daemon=True).start()

    def close(self):
        for server in (self.bridge, self.native):
            server.shutdown()
            server.server_close()

    def post(self, body):
        request = urllib.request.Request(
            f'http://127.0.0.1:{self.bridge.server_port}/v1/chat/completions',
            data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        return OPENER.open(request, timeout=5)

    def capabilities(self):
        url = f'http://127.0.0.1:{self.bridge.server_port}/ocr-llm-asm/capabilities'
        with OPENER.open(url, timeout=5) as response:
            return json.load(response)


class AdapterRegistryTests(unittest.TestCase):
    def test_registry_is_the_cli_choice_and_capability_vocabulary(self):
        registry = adapter.default_registry()
        self.assertEqual(registry.names(), ['qwen3', 'qwen35', 'qwen4', 'none'])
        for name in registry.names():
            instance = registry.get(name)
            self.assertIsInstance(instance, adapter.Dialect)
            self.assertEqual(instance.id, name)
            self.assertEqual(instance.function_tools, name != 'none')
            self.assertIs(adapter.tool_adapter(name), instance)
            self.assertIs(adapter.tool_adapter(instance), instance)
        for bad in ['bogus', '', None, 1, 'constructor']:
            with self.assertRaises(adapter.Refusal):
                adapter.tool_adapter(bad)

    def test_cli_rejects_unregistered_tool_format(self):
        result = subprocess.run(
            [sys.executable, '-B', str(PLUGIN / 'llm-asm-http.py'), '--port', '0', '--upstream-port', '0',
             '--tool-format', 'bogus', '--', 'true'],
            capture_output=True, text=True, timeout=15,
            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(result.returncode, 2)
        self.assertIn('invalid choice', result.stderr)

    def test_none_dialect_refuses_tools_without_rendering_or_decoding(self):
        with self.assertRaises(adapter.Refusal):
            adapter.render_prompt(message_body(), 'none')
        with self.assertRaises(adapter.Refusal):
            adapter.ToolDecoder({'calculate'}, tool_format='none')


class DialectGoldenTests(unittest.TestCase):
    def expected_prompt(self, name):
        tool_json = adapter.compact(TOOL)
        xmld = adapter.tool_adapter('qwen35')
        q3 = adapter.tool_adapter('qwen3')
        q35 = adapter.tool_adapter('qwen35')
        q4 = adapter.tool_adapter('qwen4')
        xml_call = xmld.serialize_call('calculate', {'a': 1})
        controls = ('For this response you must call at least one of the declared functions. '
                    'For this response call at most one function.')
        if name == 'qwen3':
            preamble = '<|im_start|>system\n' + q3.spec['toolsTemplate'].format(tools=tool_json) + '<|im_end|>\n'
            assistant = ('<|im_start|>assistant\n A \n<tool_call>\n'
                         + adapter.compact({'name': 'calculate', 'arguments': {'a': 1}})
                         + '\n</tool_call><|im_end|>\n')
            result = '<|im_start|>user\n<tool_response>\nR\n</tool_response><|im_end|>\n'
            prefix = '<|im_start|>assistant\n' + THINK_O + '\n\n' + THINK_C + '\n\n'
        elif name == 'qwen35':
            preamble = '<|im_start|>system\n' + q35.spec['toolsTemplate'].format(tools=tool_json) + '<|im_end|>\n'
            assistant = ('<|im_start|>assistant\n A \n<tool_call>\n' + xml_call + '\n</tool_call><|im_end|>\n')
            result = '<|im_start|>user\n<tool_response>\nR\n</tool_response><|im_end|>\n'
            prefix = '<|im_start|>assistant\n' + THINK_O + '\n\n' + THINK_C + '\n\n'
        else:
            self.assertEqual(name, 'qwen4')
            preamble = ('<|im_start|>system\nReasoning effort is set to off.\n\n'
                        '# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
                        'You are provided with function signatures within <tools></tools> XML tags:\n'
                        '<tools>\n' + tool_json + '\n</tools>\n\n'
                        'If you choose to call a function, use exactly this format:\n'
                        '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n'
                        '{parameter-value}\n</parameter>\n</function>\n</tool_call>'
                        '<|im_end|>\n')
            assistant = ('<|im_start|>assistant\n' + THINK_O + THINK_C + 'A'
                         + '<tool_call>\n' + xml_call + '\n</tool_call><|im_end|>\n')
            result = '<|im_start|>tool\nR\n<|im_end|>\n'
            prefix = '<|im_start|>assistant\n' + THINK_O + THINK_C
        return (preamble
                + '<|im_start|>system\nSYS<|im_end|>\n'
                + '<|im_start|>user\nU<|im_end|>\n'
                + assistant + result
                + '<|im_start|>system\n' + controls + '<|im_end|>\n'
                + prefix)

    def test_each_dialect_renders_its_exact_golden_prompt(self):
        for name in ('qwen3', 'qwen35', 'qwen4'):
            with self.subTest(format=name):
                prompt, names, mode, forced, parallel = adapter.render_prompt(message_body(), name)
                self.assertEqual(prompt, self.expected_prompt(name))
                self.assertEqual((names, mode, forced, parallel), ({'calculate'}, 'required', None, False))

    def test_only_xml_dialects_validate_schemas_and_add_a_generation_prelude(self):
        loose = message_body()
        loose['tools'] = [json.loads(json.dumps(TOOL))]
        loose['tools'][0]['function']['parameters']['properties']['a'] = {'type': ['string', 'null']}
        prompt, *_ = adapter.render_prompt(loose, 'qwen3')
        self.assertIn('"type":["string","null"]', prompt)
        for name in ('qwen35', 'qwen4'):
            prompt, *_ = adapter.render_prompt(loose, name)
            self.assertIn('"type":["string","null"]', prompt)
        bad = message_body()
        bad['tools'] = [json.loads(json.dumps(TOOL))]
        bad['tools'][0]['function']['parameters']['properties']['a'] = {'type': 'unknown'}
        for name in ('qwen35', 'qwen4'):
            with self.assertRaises(adapter.Refusal):
                adapter.render_prompt(bad, name)

        empty = {'messages': [{'role': 'user', 'content': 'U'}]}
        for name in ('qwen3', 'qwen35'):
            prompt, *_ = adapter.render_prompt(empty, name)
            self.assertTrue(prompt.startswith('<|im_start|>user\nU<|im_end|>\n'))
            self.assertNotIn('# Tools', prompt)
        prompt, *_ = adapter.render_prompt(empty, 'qwen4')
        self.assertEqual(prompt, (
            '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
            '<|im_start|>user\nU<|im_end|>\n'
            '<|im_start|>assistant\n' + THINK_O + THINK_C
        ))

    def test_each_dialect_decodes_its_own_wire_call(self):
        xmld = adapter.tool_adapter('qwen35')
        xml_schemas = xmld.schemas_for([TOOL])
        wire = {
            'qwen3': '<tool_call>' + adapter.compact({'name': 'calculate', 'arguments': {'a': 7}}) + '</tool_call>',
            'qwen35': '<tool_call>\n' + xmld.serialize_call('calculate', {'a': 7}) + '\n</tool_call>',
            'qwen4': '<tool_call>\n' + xmld.serialize_call('calculate', {'a': 7}) + '\n</tool_call>',
        }
        for name, raw in wire.items():
            with self.subTest(format=name):
                decoder = adapter.ToolDecoder(
                    {'calculate'}, tool_format=name,
                    schemas=None if name == 'qwen3' else xml_schemas)
                events = []
                for char in 'say\n' + raw:
                    events.extend(decoder.feed(char))
                events.extend(decoder.feed('', final=True))
                self.assertEqual(''.join(value for kind, value in events if kind == 'text'), 'say\n')
                self.assertEqual(len(decoder.calls), 1)
                call = decoder.calls[0]
                self.assertEqual((call['type'], call['function']['name']), ('function', 'calculate'))
                self.assertEqual(json.loads(call['function']['arguments']), {'a': 7})
                self.assertTrue(call['id'].startswith('call_'))

    def test_malformed_history_is_refused_for_every_dialect(self):
        bad_messages = [
            ['not-an-object'],
            [{'role': 'assistant', 'content': 'x', 'tool_calls': {'id': 'c1'}}],
            [{'role': 'assistant', 'content': 'x', 'tool_calls': ['not-an-object']}],
            [{'role': 'assistant', 'content': 'x', 'tool_calls': [
                {'id': ['unhashable'], 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{}'}}]}],
            [{'role': 'tool', 'tool_call_id': ['unhashable'], 'content': 'R'}],
        ]
        for name in ('qwen3', 'qwen35', 'qwen4'):
            for messages in bad_messages:
                with self.subTest(format=name, messages=messages):
                    with self.assertRaises(adapter.Refusal):
                        adapter.render_prompt({'tools': [TOOL], 'messages': messages}, name)


class AdapterHttpTests(unittest.TestCase):
    def test_capabilities_endpoint_reports_each_registered_dialect(self):
        for name in ('qwen3', 'qwen35', 'qwen4', 'none'):
            with self.subTest(format=name):
                bridge = Bridge(name)
                try:
                    self.assertEqual(bridge.capabilities(), {
                        'functionTools': name != 'none', 'format': name,
                        'strict': False, 'defaultTemperature': 0,
                        'templateSource': 'builtin' if name == 'qwen4' else 'structured',
                    })
                finally:
                    bridge.close()

    def test_buffered_http_round_trip_keeps_qwen3_and_qwen35_wiring(self):
        xmld = adapter.tool_adapter('qwen35')
        replies = {
            'qwen3': '<tool_call>' + adapter.compact({'name': 'calculate', 'arguments': {'a': 7}}) + '</tool_call>',
            'qwen35': '<tool_call>\n' + xmld.serialize_call('calculate', {'a': 7}) + '\n</tool_call>',
        }
        body = {
            'model': 'local/m', 'stream': False, 'tools': [TOOL],
            'messages': [
                {'role': 'user', 'content': 'U'},
                {'role': 'assistant', 'content': 'A', 'tool_calls': [
                    {'id': 'c1', 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{"a":1}'}}]},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': 'R'},
            ],
        }
        for name, reply in replies.items():
            with self.subTest(format=name):
                bridge = Bridge(name, reply)
                try:
                    with bridge.post(body) as response:
                        value = json.load(response)
                    path, upstream = bridge.native.received[-1]
                    self.assertEqual(path, '/v1/completions')
                    dialect = adapter.tool_adapter(name)
                    prompt = upstream['prompt']
                    self.assertTrue(prompt.startswith('<|im_start|>system\n'))
                    self.assertTrue(prompt.endswith(dialect.frame('generationPrefix')))
                    self.assertIn('<tool_response>\nR\n</tool_response>', prompt)
                    if name == 'qwen3':
                        self.assertIn(adapter.compact({'name': 'calculate', 'arguments': {'a': 1}}), prompt)
                    else:
                        self.assertIn(dialect.serialize_call('calculate', {'a': 1}), prompt)
                    choice = value['choices'][0]
                    self.assertEqual(choice['finish_reason'], 'tool_calls')
                    call = choice['message']['tool_calls'][0]
                    self.assertEqual(call['function']['name'], 'calculate')
                    self.assertEqual(json.loads(call['function']['arguments']), {'a': 7})
                finally:
                    bridge.close()

    def test_none_dialect_refuses_tool_requests_before_upstream(self):
        bridge = Bridge('none', 'never')
        try:
            body = {'model': 'local/m', 'stream': False, 'tools': [TOOL],
                    'messages': [{'role': 'user', 'content': 'U'}]}
            with self.assertRaises(urllib.error.HTTPError) as error:
                bridge.post(body)
            self.assertEqual(error.exception.code, 400)
            value = json.loads(error.exception.read())
            error.exception.close()
            self.assertEqual(value['error']['code'], 'unsupported_parameter')
            self.assertIn('not supported', value['error']['message'])
            self.assertEqual(bridge.native.received, [])
        finally:
            bridge.close()

    def test_malformed_messages_do_not_crash_the_tool_path_with_502(self):
        bridge = Bridge('qwen3')
        try:
            body = {'model': 'local/m', 'stream': False, 'tools': [TOOL],
                    'messages': [{'role': 'tool', 'tool_call_id': ['unhashable'], 'content': 'R'}]}
            with self.assertRaises(urllib.error.HTTPError) as error:
                bridge.post(body)
            self.assertEqual(error.exception.code, 400)
            error.exception.read()
            error.exception.close()
            self.assertEqual(bridge.native.received, [])
        finally:
            bridge.close()


class RequestClassificationTests(unittest.TestCase):
    def test_mentions_tools_recognizes_tools_and_tool_history_only(self):
        self.assertTrue(adapter.mentions_tools({'tools': [TOOL]}))
        self.assertTrue(adapter.mentions_tools({'messages': [{'role': 'tool', 'content': 'R'}]}))
        self.assertTrue(adapter.mentions_tools({'messages': [{'role': 'assistant', 'tool_calls': [{}]}]}))
        self.assertFalse(adapter.mentions_tools({'messages': [{'role': 'user', 'content': 'U'}]}))
        self.assertFalse(adapter.mentions_tools({'tools': [], 'messages': [{'role': 'user', 'content': 'U'}]}))
        self.assertFalse(adapter.mentions_tools({'messages': 'not-a-list'}))
        self.assertFalse(adapter.mentions_tools({'messages': ['not-an-object']}))


if __name__ == '__main__':
    unittest.main()
