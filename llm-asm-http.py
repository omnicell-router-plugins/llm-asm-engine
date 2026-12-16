"""Qwen3 function-tool HTTP adapter; all token generation stays in official SASS.

Uses the model's ChatML tool convention over the official raw-completion API.
No tools are executed here. Clients execute the returned function calls.
"""
import argparse
import http.client
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import signal
import subprocess
import threading
import urllib.error
import urllib.request
import uuid
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location('qwen35_tools', Path(__file__).with_name('qwen35_tools.py'))
qwen35 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qwen35)

MAX_BODY = 65536  # The pinned upstream HTTP parser's own request limit.
DEFAULT_MAX_TOKENS = 2048  # Pinned native server's maximum supported generation.
TOOLS_PROMPT = '''# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>'''
OPEN, CLOSE = '<tool_call>', '</tool_call>'


class Refusal(ValueError):
    pass

class UpstreamFailure(RuntimeError):
    pass


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def generation_defaults(body, default_temperature=0):
    body = dict(body)
    # Package default: greedy decoding. Explicit client sampling wins.
    if body.get('temperature') is None:
        body['temperature'] = default_temperature
    temperature = body['temperature']
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise Refusal('Temperature must be a finite number in 0..2')
    old, new = body.get('max_tokens'), body.get('max_completion_tokens')
    if old is not None and new is not None and old != new:
        raise Refusal('Conflicting output token limits')
    limit = old if old is not None else new if new is not None else DEFAULT_MAX_TOKENS
    if type(limit) is not int or not 1 <= limit <= DEFAULT_MAX_TOKENS:
        raise Refusal('Output token limit must be 1..2048')
    body['max_tokens'] = limit
    body.pop('max_completion_tokens', None)
    return body


def text_content(value):
    if value is None:
        return ''
    if not isinstance(value, str):
        raise Refusal('Only text message content is supported')
    return value


def tool_policy(body):
    tools = body.get('tools') or []
    if not isinstance(tools, list):
        raise Refusal('tools must be an array')
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get('type') != 'function':
            raise Refusal('Only function tools are supported')
        function = tool.get('function')
        if not isinstance(function, dict) or not isinstance(function.get('name'), str) or not function['name'] or function['name'] in names:
            raise Refusal('Function names must be nonempty and unique')
        if function.get('strict') is True:
            raise Refusal('tools.strict requires constrained decoding and is not supported')
        if function.get('cache_control') or tool.get('cache_control'):
            raise Refusal('Tool cache controls are not supported')
        names.add(function['name'])
    choice = body.get('tool_choice', 'auto')
    forced = None
    if isinstance(choice, dict) and choice.get('type') == 'function':
        forced = choice.get('function', {}).get('name')
        if forced not in names:
            raise Refusal('tool_choice names an undeclared function')
        mode = 'required'
    elif choice in ('auto', 'none', 'required'):
        mode = choice
    else:
        raise Refusal('Unsupported tool_choice')
    if mode == 'required' and not names:
        raise Refusal('Required tool choice needs function definitions')
    parallel = body.get('parallel_tool_calls', True)
    if not isinstance(parallel, bool):
        raise Refusal('parallel_tool_calls must be boolean')
    return tools, names, mode, forced, parallel


def render_prompt(body, tool_format='qwen3'):
    tools, names, mode, forced, parallel = tool_policy(body)
    messages = body.get('messages')
    if not isinstance(messages, list) or not messages:
        raise Refusal('messages must be a nonempty array')
    pieces = []
    # This is the Qwen3 tool template, not a replacement for client messages.
    # Every client message retains its content and position below.
    if tools:
        template = qwen35.PROMPT if tool_format == 'qwen35' else TOOLS_PROMPT
        if tool_format == 'qwen35':
            try: qwen35.schemas_for(tools)
            except ValueError as error: raise Refusal(str(error)) from error
        pieces.append('<|im_start|>system\n' + template.format(tools='\n'.join(compact(tool) for tool in tools)) + '<|im_end|>\n')
    calls = {}
    for message in messages:
        role = message.get('role')
        content = text_content(message.get('content'))
        if role in ('system', 'user', 'assistant'):
            pieces.append(f'<|im_start|>{role}\n' + content)
            previous = message.get('tool_calls') or []
            if previous and role != 'assistant':
                raise Refusal('Only assistant messages may contain tool calls')
            for call in previous:
                if call.get('type') != 'function' or not call.get('id') or call['id'] in calls:
                    raise Refusal('Invalid or duplicate history tool call')
                function = call.get('function', {})
                if not isinstance(function.get('name'), str):
                    raise Refusal('Missing history function name')
                try:
                    arguments = json.loads(function.get('arguments', '{}'))
                except (TypeError, ValueError) as error:
                    raise Refusal('History function arguments must be JSON') from error
                if not isinstance(arguments, dict):
                    raise Refusal('Function arguments must be an object')
                calls[call['id']] = function['name']
                try:
                    encoded = qwen35.serialize_call(function['name'], arguments) if tool_format == 'qwen35' else compact({'name': function['name'], 'arguments': arguments})
                except ValueError as error: raise Refusal(str(error)) from error
                pieces.append(('\n' if content else '') + OPEN + '\n' + encoded + '\n' + CLOSE)
                content = ''
            pieces.append('<|im_end|>\n')
        elif role == 'tool':
            if message.get('tool_call_id') not in calls:
                raise Refusal('Tool result has no preceding matching call id')
            pieces.append('<|im_start|>user\n<tool_response>\n' + content + '\n</tool_response><|im_end|>\n')
        else:
            raise Refusal('Unsupported message role: ' + str(role))
    controls = []
    if mode == 'none':
        controls.append('For this response do not call any tools.')
    elif forced:
        controls.append('For this response you must call the function ' + compact(forced) + '.')
    elif mode == 'required':
        controls.append('For this response you must call at least one of the declared functions.')
    if not parallel:
        controls.append('For this response call at most one function.')
    if controls:
        pieces.append('<|im_start|>system\n' + ' '.join(controls) + '<|im_end|>\n')
    pieces.append('<|im_start|>assistant\n<think>\n\n</think>\n\n')
    return ''.join(pieces), names, mode, forced, parallel


class ToolDecoder:
    """Emit ordinary text immediately; retain only a candidate function block.

    Function arguments are emitted after the complete JSON block is validated.
    Fenced examples, incomplete calls and unknown names never become tool calls.
    """
    def __init__(self, names, mode='auto', forced=None, parallel=True, tool_format='qwen3', schemas=None):
        self.names, self.mode, self.forced, self.parallel = names, mode, forced, parallel
        self.tool_format, self.schemas = tool_format, schemas
        self.pending = ''
        self.in_call = False
        self.calls = []
        self.text = ''

    def feed(self, text, final=False):
        self.pending += text
        output = []
        def emit(value):
            if value:
                self.text += value
                output.append(('text', value))
        while self.pending:
            if self.in_call:
                end = self.pending.find(CLOSE)
                if end < 0:
                    if len(self.pending.encode()) > MAX_BODY or final:
                        raise Refusal('Incomplete or oversized generated tool call')
                    break
                raw, self.pending = self.pending[:end], self.pending[end + len(CLOSE):]
                try:
                    call = qwen35.parse_call(raw, self.schemas) if self.tool_format == 'qwen35' else json.loads(raw)
                except ValueError as error:
                    raise Refusal('Generated function call is not valid JSON') from error
                if not isinstance(call, dict) or set(call) != {'name', 'arguments'} or call['name'] not in self.names or not isinstance(call['arguments'], dict):
                    raise Refusal('Generated function call has an undeclared name or invalid arguments')
                if self.mode == 'none' or (self.forced and call['name'] != self.forced) or (not self.parallel and self.calls):
                    raise Refusal('Generated function call violates tool_choice or parallel_tool_calls')
                item = {'id': 'call_' + uuid.uuid4().hex, 'type': 'function', 'function': {'name': call['name'], 'arguments': compact(call['arguments'])}}
                self.calls.append(item)
                output.append(('call', item))
                self.in_call = False
                continue
            start = self.pending.find(OPEN)
            if start >= 0:
                before = self.pending[:start]
                context = self.text + before
                # A native call opens on its own line, outside markdown fences.
                fenced = sum(line.lstrip().startswith(('```', '~~~')) for line in context.splitlines()) % 2
                line_prefix = context.rsplit('\n', 1)[-1]
                if fenced or line_prefix.strip():
                    emit(self.pending[:start + len(OPEN)])
                    self.pending = self.pending[start + len(OPEN):]
                    continue
                emit(before)
                self.pending = self.pending[start + len(OPEN):]
                self.in_call = True
                continue
            keep = 0
            if not final:
                for length in range(1, min(len(OPEN), len(self.pending)) + 1):
                    if OPEN.startswith(self.pending[-length:]):
                        keep = length
            if keep:
                emit(self.pending[:-keep])
                self.pending = self.pending[-keep:]
            else:
                emit(self.pending)
                self.pending = ''
            break
        if final and self.in_call:
            raise Refusal('Incomplete generated tool call')
        if final and self.mode == 'required' and not self.calls:
            raise Refusal('Model did not satisfy required tool choice')
        return output


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    # Token-sized SSE writes must not wait for Nagle/delayed-ACK cycles.
    disable_nagle_algorithm = True

    def setup(self):
        super().setup()
        self.connection.settimeout(60)
        self.headers_started = False

    def end_headers(self):
        self.headers_started = True
        super().end_headers()

    def handle_one_request(self):
        self.headers_started = False
        super().handle_one_request()

    def log_message(self, *_):
        pass

    def json(self, status, value):
        data = compact(value).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def upstream(self, path, body=None):
        data = compact(body).encode() if body is not None else None
        # Loopback traffic must never inherit an operator's HTTP_PROXY.
        connection = http.client.HTTPConnection('127.0.0.1', self.server.upstream_port, timeout=300)
        try:
            connection.request('POST' if data is not None else 'GET', path, body=data, headers={'Content-Type': 'application/json'})
            response = connection.getresponse()
            if response.status >= 400:
                detail = response.read(MAX_BODY).decode('utf8', errors='replace')
                raise UpstreamFailure(f'Native engine HTTP {response.status}: {detail}')
            return response
        except Exception:
            connection.close()
            raise

    def relay(self, path, body=None):
        with self.upstream(path, body) as response:
            self.send_response(response.status)
            self.send_header('Content-Type', response.headers.get('Content-Type', 'application/json'))
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True
            while chunk := response.read1(4096):
                self.wfile.write(chunk)
                self.wfile.flush()

    def do_GET(self):
        try:
            if self.path == '/ocr-llm-asm/capabilities':
                fmt = getattr(self.server, 'tool_format', 'qwen3')
                return self.json(200, {'functionTools': fmt != 'none', 'format': fmt, 'strict': False, 'defaultTemperature': getattr(self.server, 'default_temperature', 0)})
            if self.path not in ('/health', '/v1/models'):
                return self.json(404, {'error': {'message': 'Unknown route'}})
            self.relay(self.path)
        except Exception as error:
            if self.headers_started:
                self.close_connection = True
            else:
                self.json(503, {'error': {'message': str(error), 'code': 'engine_not_ready'}})

    def do_POST(self):
        streaming = False
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length < 1 or length > MAX_BODY:
                raise Refusal('Request body must be 1..65536 bytes')
            body = json.loads(self.rfile.read(length))
            if self.path != '/v1/chat/completions':
                return self.json(404, {'error': {'message': 'Unknown route'}})
            if not isinstance(body, dict):
                raise Refusal('Request must be an object')
            body = generation_defaults(body, getattr(self.server, 'default_temperature', 0))
            has_tools = bool(body.get('tools')) or any(message.get('role') == 'tool' or message.get('tool_calls') for message in body.get('messages', []))
            if not has_tools:
                # The existing native text path remains byte-semantically the same.
                return self.relay(self.path, body)
            tool_format = getattr(self.server, 'tool_format', 'qwen3')
            if tool_format == 'none':
                raise Refusal('Function tools are not supported by this model family')
            prompt, names, mode, forced, parallel = render_prompt(body, tool_format)
            schemas = qwen35.schemas_for(body.get('tools') or []) if tool_format == 'qwen35' else None
            decoder = ToolDecoder(names, mode, forced, parallel, tool_format, schemas)
            request = {key: body[key] for key in ('model', 'stream', 'temperature', 'stop', 'stream_options') if key in body}
            request['max_tokens'] = body['max_tokens']
            request['prompt'] = prompt
            with self.upstream('/v1/completions', request) as response:
                if not body.get('stream'):
                    value = json.load(response)
                    events = decoder.feed(value['choices'][0]['text'], final=True)
                    message = {'role': 'assistant', 'content': ''.join(value for kind, value in events if kind == 'text') or None}
                    if decoder.calls:
                        message['tool_calls'] = decoder.calls
                    return self.json(200, {'id': value['id'], 'object': 'chat.completion', 'created': value['created'], 'model': value['model'], 'choices': [{'index': 0, 'message': message, 'finish_reason': 'tool_calls' if decoder.calls else value['choices'][0]['finish_reason']}], 'usage': value.get('usage')})
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.close_connection = True
                streaming = True
                usage = None
                frame = None
                finish_reason = 'stop'
                saw_done = False
                saw_finish = False
                def send(value):
                    self.wfile.write(('data: ' + compact(value) + '\n\n').encode())
                    self.wfile.flush()
                def emit(events):
                    for kind, value in events:
                        delta = {'content': value} if kind == 'text' else {'tool_calls': [{'index': decoder.calls.index(value), **value}]}
                        send({**frame, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})
                for raw in response:
                    if not raw.startswith(b'data: '):
                        continue
                    if raw[6:].strip() == b'[DONE]':
                        saw_done = True
                        break
                    value = json.loads(raw[6:])
                    if value.get('error'):
                        raise UpstreamFailure('Native stream returned an error: ' + compact(value['error']))
                    if frame is None:
                        frame = {key: value[key] for key in ('id', 'created', 'model')}
                        frame['object'] = 'chat.completion.chunk'
                        send({**frame, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})
                    if value.get('usage') is not None:
                        usage = value['usage']
                    for choice in value.get('choices', []):
                        emit(decoder.feed(choice.get('text', '')))
                        if choice.get('finish_reason'):
                            finish_reason = choice['finish_reason']
                            saw_finish = True
                if frame is None:
                    raise Refusal('Empty upstream stream')
                if not saw_done or not saw_finish:
                    raise UpstreamFailure('Native stream ended without its terminal events')
                emit(decoder.feed('', final=True))
                send({**frame, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls' if decoder.calls else finish_reason}]})
                if body.get('stream_options', {}).get('include_usage') and usage is not None:
                    send({**frame, 'choices': [], 'usage': usage})
                self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # Closing the upstream response also cancels native generation.
            pass
        except Exception as error:
            value = {'error': {'message': str(error), 'type': 'invalid_request_error', 'code': 'unsupported_parameter' if isinstance(error, Refusal) else 'engine_error'}}
            if streaming:
                try:
                    self.wfile.write(('data: ' + compact(value) + '\n\ndata: [DONE]\n\n').encode())
                    self.wfile.flush()
                except OSError:
                    pass
            else:
                if self.headers_started:
                    self.close_connection = True
                else:
                    self.json(400 if isinstance(error, (Refusal, ValueError)) else 502, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--upstream-port', type=int, required=True)
    parser.add_argument('--tool-format', choices=['qwen3', 'qwen35', 'none'], default='qwen3')
    parser.add_argument('--default-temperature', type=float, default=0)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 0 <= args.default_temperature <= 2:
        parser.error('Default temperature must be finite and in 0..2')
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('Native engine command is required')
    parent = os.getpid()
    def death_signal():
        if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0 or os.getppid() != parent:
            os._exit(1)
    child = subprocess.Popen(command, start_new_session=True, preexec_fn=death_signal)
    server = None
    def stop(*_):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
        server.daemon_threads = True
        server.upstream = f'http://127.0.0.1:{args.upstream_port}'
        server.upstream_port = args.upstream_port
        server.tool_format = args.tool_format
        server.default_temperature = args.default_temperature
        def watch():
            child.wait()
            server.shutdown()
        threading.Thread(target=watch, daemon=True).start()
        server.serve_forever(poll_interval=0.1)
        raise SystemExit(child.returncode or 1)
    finally:
        if server is not None:
            server.server_close()
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


if __name__ == '__main__':
    main()
