"""Function-tool HTTP adapter for the official llm.asm SASS engine.

Dialect definitions (prompts, chat frames, call delimiters, codecs) are loaded
from the plugin's ``dialects/`` resources and may be extended or overridden at
startup (``--dialects-dir``). Chat templates can come from the bundled dialect
resources (built-in) or from an external file / the model's GGUF metadata
(``--chat-template`` / ``--model``). No tools are executed here; clients
execute the returned function calls.
"""
import argparse
from contextlib import contextmanager
import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

_HERE = Path(__file__).resolve().parent
for _entry in (_HERE, _HERE / 'vendor'):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import tool_dialects  # noqa: E402
from tool_dialects import Dialect, DialectError  # noqa: E402

MAX_BODY = 65536  # The pinned upstream HTTP parser's own request limit.
DEFAULT_MAX_TOKENS = 2048  # Pinned native server's maximum supported generation.
RELAY_CHUNK = 65536  # Byte cap per relay read; read1 still returns available data.

_DEFAULT_REGISTRY = None


class Refusal(ValueError):
    pass


class UpstreamFailure(RuntimeError):
    pass


class ClientDisconnected(OSError):
    """The client side failed; abort upstream without another reply."""


class UpstreamCall:
    """Cancellation handle for one request's upstream exchange.

    The disconnect watcher calls ``abort()`` when the client leaves. If the
    upstream socket already exists it is shut down, waking the handler's
    blocked read and telling the native engine its peer is gone, so a request
    the client abandoned does not keep generating on the GPU.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._sock = None
        self.aborted = False

    def attach(self, sock):
        with self._lock:
            if self.aborted:
                return False
            self._sock = sock
            return True

    def release(self):
        with self._lock:
            self._sock = None

    def abort(self):
        with self._lock:
            self.aborted = True
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class DisconnectMonitor:
    """Watch an idle client socket for FIN/RST while its response is pending.

    After the request body is read a normal HTTP client sends nothing until
    the response arrives, so readability means it closed (EOF) or reset the
    connection. Generation can take minutes during a long prefill or buffered
    request, when nothing is written and a failing write would never notice.
    A readable socket carrying extra bytes is a pipelined request, not a
    disconnect, and ends monitoring. ``stop()`` joins the watcher so it can
    never abort a later keep-alive exchange.
    """

    def __init__(self, sock, call):
        self.sock = sock
        self.call = call
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name='client-watch', daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self):
        try:
            while not self._stop.is_set():
                readable, _, errored = select.select([self.sock], [], [self.sock], 0.2)
                if self._stop.is_set():
                    return
                if errored:
                    self.call.abort()
                    return
                if not readable:
                    continue
                try:
                    data = self.sock.recv(1, socket.MSG_PEEK)
                except BlockingIOError:
                    continue
                except OSError:
                    self.call.abort()
                    return
                if not data:
                    self.call.abort()
                    return
                # Client sent more bytes: a pipelined request, not a disconnect.
                return
        except (OSError, ValueError):
            if not self._stop.is_set():
                self.call.abort()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def default_registry():
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        try:
            _DEFAULT_REGISTRY = tool_dialects.default_registry()
        except DialectError as error:
            raise Refusal(str(error)) from error
    return _DEFAULT_REGISTRY


def tool_adapter(value, registry=None):
    """Resolve a dialect name (or pass an already-resolved Dialect); fail closed."""
    if isinstance(value, Dialect):
        return value
    reg = registry or default_registry()
    try:
        return reg.get(value)
    except DialectError as error:
        raise Refusal(str(error)) from None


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


def mentions_tools(body):
    """Whether the request needs the tool path (tools or tool history)."""
    if body.get('tools'):
        return True
    messages = body.get('messages')
    if not isinstance(messages, list):
        return False
    return any(isinstance(message, dict) and (message.get('role') == 'tool' or message.get('tool_calls'))
               for message in messages)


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


def policy_controls(dialect, mode, forced, parallel):
    controls = dialect.common.get('policyControls') or {}
    pieces = []
    if mode == 'none':
        pieces.append(controls['none'])
    elif forced:
        pieces.append(controls['forced'].format(name=compact(forced)))
    elif mode == 'required':
        pieces.append(controls['required'])
    if not parallel:
        pieces.append(controls['noParallel'])
    return pieces


def _structured_preamble(dialect, tools):
    notice = dialect.spec.get('notice')
    if not tools and not notice:
        return ''
    lead = notice or ''
    if tools:
        template = dialect.spec.get('toolsTemplate')
        if not isinstance(template, str):
            raise Refusal('Dialect %r has no tools template' % dialect.id)
        try:
            block = template.format(tools='\n'.join(compact(tool) for tool in tools))
        except (ValueError, KeyError, IndexError) as error:
            raise Refusal('Dialect %r tools template is invalid: %s' % (dialect.id, error)) from error
        lead = lead + '\n\n' + block if lead else block
    return dialect.template('systemPreamble').format(lead=lead)


def _validate_history_call(dialect, call, calls):
    if not isinstance(call, dict):
        raise Refusal('Invalid or duplicate history tool call')
    call_id = call.get('id')
    if (not isinstance(call_id, (str, int)) or isinstance(call_id, bool)
            or not call_id or call_id in calls or call.get('type') != 'function'):
        raise Refusal('Invalid or duplicate history tool call')
    function = call.get('function')
    if not isinstance(function, dict) or not isinstance(function.get('name'), str):
        raise Refusal('Missing history function name')
    try:
        arguments = json.loads(function.get('arguments', '{}'))
    except (TypeError, ValueError) as error:
        raise Refusal('History function arguments must be JSON') from error
    if not isinstance(arguments, dict):
        raise Refusal('Function arguments must be an object')
    calls[call_id] = function['name']
    try:
        encoded = dialect.serialize_call(function['name'], arguments)
    except ValueError as error:
        raise Refusal(str(error)) from error
    return call_id, function['name'], arguments, encoded


def _render_parts(body, dialect):
    """Render the prompt and return its tools, policy and parsed schemas."""
    if not dialect.function_tools:
        raise Refusal('Function tools are not supported by this model family')
    tools, names, mode, forced, parallel = tool_policy(body)
    try:
        schemas = dialect.schemas_for(tools)
    except ValueError as error:
        raise Refusal(str(error)) from error
    messages = body.get('messages')
    if not isinstance(messages, list) or not messages:
        raise Refusal('messages must be a nonempty array')
    using_template = dialect.template_text is not None
    if not using_template:
        try:
            messages = dialect.order_messages(messages)
        except (DialectError, ValueError) as error:
            raise Refusal(str(error)) from error

    call_block = dialect.template('callBlock')
    pieces = []
    normalized = []
    if not using_template:
        preamble = _structured_preamble(dialect, tools)
        if preamble:
            pieces.append(preamble)

    calls = {}
    for message in messages:
        if not isinstance(message, dict):
            raise Refusal('Each message must be an object')
        role = message.get('role')
        content = text_content(message.get('content'))
        if role in ('system', 'user', 'assistant'):
            if not using_template:
                head_template = dialect.frame('assistantTemplate') if role == 'assistant' else None
                if head_template:
                    head_content = content.strip() if dialect.frame('assistantTrim') else content
                    pieces.append(head_template.format(content=head_content))
                else:
                    pieces.append(dialect.frame('messageTemplate').format(role=role, content=content))
            previous = message.get('tool_calls') or []
            if not isinstance(previous, list):
                raise Refusal('tool_calls must be an array')
            if previous and role != 'assistant':
                raise Refusal('Only assistant messages may contain tool calls')
            rendered_calls = []
            for call in previous:
                call_id, name, arguments, encoded = _validate_history_call(dialect, call, calls)
                if using_template:
                    rendered_calls.append({
                        'id': call_id, 'type': 'function',
                        'function': {'name': name, 'arguments': arguments},
                    })
                else:
                    gap = dialect.frame('callGap') if content else ''
                    pieces.append(gap + call_block.format(
                        open=dialect.call_open, encoded=encoded, close=dialect.call_close))
                    content = ''
            if using_template:
                item = {'role': role, 'content': content}
                if rendered_calls:
                    item['tool_calls'] = rendered_calls
                normalized.append(item)
            else:
                pieces.append(dialect.frame('messageClose'))
        elif role == 'tool':
            tool_call_id = message.get('tool_call_id')
            if (not isinstance(tool_call_id, (str, int)) or isinstance(tool_call_id, bool)
                    or tool_call_id not in calls):
                raise Refusal('Tool result has no preceding matching call id')
            if using_template:
                normalized.append({'role': 'tool', 'tool_call_id': tool_call_id, 'content': content})
            else:
                pieces.append(dialect.frame('toolResult').format(content=content))
        else:
            raise Refusal('Unsupported message role: ' + str(role))

    controls = policy_controls(dialect, mode, forced, parallel)
    if using_template:
        if controls:
            normalized.append({'role': 'system', 'content': ' '.join(controls)})
        try:
            prompt = dialect.render_template(normalized, tools)
        except DialectError as error:
            raise Refusal(str(error)) from error
    else:
        if controls:
            pieces.append(dialect.template('controlMessage').format(controls=' '.join(controls)))
        pieces.append(dialect.frame('generationPrefix'))
        prompt = ''.join(pieces)
    return prompt, names, mode, forced, parallel, schemas


def render_prompt(body, tool_format='qwen3', registry=None):
    dialect = tool_adapter(tool_format, registry)
    prompt, names, mode, forced, parallel, _schemas = _render_parts(body, dialect)
    return prompt, names, mode, forced, parallel


class ToolDecoder:
    """Emit ordinary text immediately; retain only a candidate function block.

    Function arguments are emitted after the complete call block is validated.
    Fenced examples, incomplete calls and unknown names never become tool calls.
    """
    def __init__(self, names, mode='auto', forced=None, parallel=True, tool_format='qwen3', schemas=None, registry=None):
        self.names, self.mode, self.forced, self.parallel = names, mode, forced, parallel
        self.dialect = tool_adapter(tool_format, registry)
        if not self.dialect.function_tools:
            raise Refusal('Function tools are not supported by this model family')
        try:
            self.open_tag, self.close_tag = self.dialect.call_open, self.dialect.call_close
        except DialectError as error:
            raise Refusal(str(error)) from error
        self.tool_format, self.schemas = self.dialect.id, schemas
        self.pending = ''
        self.in_call = False
        self.calls = []
        self._parts = []

    @property
    def text(self):
        return ''.join(self._parts)

    def _oversized(self):
        size = len(self.pending)
        # UTF-8 is at most 4 bytes per code point: skip encoding small chunks
        # while keeping the exact 64 KiB byte bound for the pending call.
        return size > MAX_BODY or (size * 4 > MAX_BODY and len(self.pending.encode()) > MAX_BODY)

    def feed(self, text, final=False):
        self.pending += text
        output = []
        def emit(value):
            if value:
                self._parts.append(value)
                output.append(('text', value))
        while self.pending:
            if self.in_call:
                end = self.pending.find(self.close_tag)
                if end < 0:
                    if final or self._oversized():
                        raise Refusal('Incomplete or oversized generated tool call')
                    break
                raw, self.pending = self.pending[:end], self.pending[end + len(self.close_tag):]
                try:
                    call = self.dialect.parse_call(raw, self.schemas)
                except ValueError as error:
                    raise Refusal('Generated function call is invalid') from error
                if not isinstance(call, dict) or set(call) != {'name', 'arguments'} or call['name'] not in self.names or not isinstance(call['arguments'], dict):
                    raise Refusal('Generated function call has an undeclared name or invalid arguments')
                if self.mode == 'none' or (self.forced and call['name'] != self.forced) or (not self.parallel and self.calls):
                    raise Refusal('Generated function call violates tool_choice or parallel_tool_calls')
                item = {'id': 'call_' + uuid.uuid4().hex, 'type': 'function', 'function': {'name': call['name'], 'arguments': compact(call['arguments'])}}
                self.calls.append(item)
                output.append(('call', item))
                self.in_call = False
                continue
            start = self.pending.find(self.open_tag)
            if start >= 0:
                before = self.pending[:start]
                context = ''.join(self._parts) + before
                # A native call opens on its own line, outside markdown fences.
                fenced = sum(line.lstrip().startswith(('```', '~~~')) for line in context.splitlines()) % 2
                line_prefix = context.rsplit('\n', 1)[-1]
                if fenced or (line_prefix.strip() and not self.dialect.inline_calls):
                    emit(self.pending[:start + len(self.open_tag)])
                    self.pending = self.pending[start + len(self.open_tag):]
                    continue
                emit(before)
                self.pending = self.pending[start + len(self.open_tag):]
                self.in_call = True
                continue
            keep = 0
            if not final:
                for length in range(1, min(len(self.open_tag), len(self.pending)) + 1):
                    if self.open_tag.startswith(self.pending[-length:]):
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

    def dialect(self):
        value = getattr(self.server, 'dialect', None)
        if value is not None:
            return value
        return tool_adapter(getattr(self.server, 'tool_format', 'qwen3'))

    def json(self, status, value):
        data = compact(value).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        if self.close_connection:
            self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(data)

    @contextmanager
    def upstream(self, path, body=None, call=None):
        data = compact(body).encode() if body is not None else None
        # Loopback traffic must never inherit an operator's HTTP_PROXY.
        connection = http.client.HTTPConnection('127.0.0.1', self.server.upstream_port, timeout=300)
        response = None
        try:
            connection.connect()
            if call is not None and (call.aborted or not call.attach(connection.sock)):
                raise ClientDisconnected()
            try:
                connection.request('POST' if data is not None else 'GET', path, body=data, headers={'Content-Type': 'application/json'})
                response = connection.getresponse()
                if response.status >= 400:
                    detail = response.read(MAX_BODY).decode('utf8', errors='replace')
                    if call is not None and call.aborted:
                        raise ClientDisconnected()
                    raise UpstreamFailure(f'Native engine HTTP {response.status}: {detail}')
            except (OSError, http.client.HTTPException):
                if call is not None and call.aborted:
                    raise ClientDisconnected() from None
                raise
            if call is not None and call.aborted:
                raise ClientDisconnected()
            yield response
        finally:
            # Close both deterministically: exiting the block must cancel the
            # native generation and release the descriptor before the next
            # request rather than leaving it to the GC.
            if call is not None:
                call.release()
            if response is not None:
                response.close()
            connection.close()

    def relay(self, path, body=None, call=None):
        with self.upstream(path, body, call) as response:
            if call is not None and call.aborted:
                raise ClientDisconnected()
            status = response.status
            expected = response.length
            bodyless = status in (204, 304) or 100 <= status < 200
            # Only a length-delimited body can keep the connection reusable;
            # chunked and close-delimited responses still need Connection: close.
            keep_alive = (self.request_version == 'HTTP/1.1' and not response.chunked
                          and expected is not None)
            try:
                self.send_response(status)
                self.send_header('Content-Type', response.headers.get('Content-Type', 'application/json'))
                if keep_alive:
                    if not bodyless:
                        self.send_header('Content-Length', str(expected))
                else:
                    self.send_header('Connection', 'close')
                    self.close_connection = True
                self.end_headers()
            except OSError as error:
                raise ClientDisconnected() from error
            if keep_alive:
                while expected > 0:
                    chunk = response.read1(min(RELAY_CHUNK, expected))
                    if not chunk:
                        if call is not None and call.aborted:
                            raise ClientDisconnected()
                        self.close_connection = True
                        raise UpstreamFailure('Native response ended before Content-Length')
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except OSError as error:
                        raise ClientDisconnected() from error
                    expected -= len(chunk)
            else:
                while chunk := response.read1(RELAY_CHUNK):
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except OSError as error:
                        raise ClientDisconnected() from error
                if call is not None and call.aborted:
                    raise ClientDisconnected()

    def do_GET(self):
        try:
            if self.path == '/ocr-llm-asm/capabilities':
                dialect = self.dialect()
                return self.json(200, {
                    'functionTools': dialect.function_tools,
                    'format': dialect.id,
                    'strict': False,
                    'defaultTemperature': getattr(self.server, 'default_temperature', 0),
                    'templateSource': dialect.template_source or 'structured',
                })
            if self.path not in ('/health', '/v1/models'):
                return self.json(404, {'error': {'message': 'Unknown route'}})
            self.relay(self.path)
        except (BrokenPipeError, ConnectionResetError, ClientDisconnected):
            self.close_connection = True
        except Exception as error:
            if self.headers_started:
                self.close_connection = True
            else:
                try:
                    self.json(503, {'error': {'message': str(error), 'code': 'engine_not_ready'}})
                except OSError:
                    self.close_connection = True

    def do_POST(self):
        streaming = False
        body_read = False
        call = None
        monitor = None
        try:
            try:
                length = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                raise Refusal('Invalid Content-Length') from None
            if length < 1 or length > MAX_BODY:
                raise Refusal('Request body must be 1..65536 bytes')
            raw_body = self.rfile.read(length)
            body_read = True
            body = json.loads(raw_body)
            if self.path != '/v1/chat/completions':
                return self.json(404, {'error': {'message': 'Unknown route'}})
            if not isinstance(body, dict):
                raise Refusal('Request must be an object')
            # Every generation request is watched for client FIN/RST from here
            # on: a long prefill or a buffered request writes nothing, so a
            # write failure would detect an abandoned client far too late.
            call = UpstreamCall()
            monitor = DisconnectMonitor(self.connection, call).start()
            body = generation_defaults(body, getattr(self.server, 'default_temperature', 0))
            if not mentions_tools(body):
                # The existing native text path remains byte-semantically the same.
                return self.relay(self.path, body, call)
            dialect = self.dialect()
            prompt, names, mode, forced, parallel, schemas = _render_parts(body, dialect)
            decoder = ToolDecoder(names, mode, forced, parallel, dialect, schemas)
            request = {key: body[key] for key in ('model', 'stream', 'temperature', 'stop', 'stream_options') if key in body}
            request['max_tokens'] = body['max_tokens']
            request['prompt'] = prompt
            with self.upstream('/v1/completions', request, call) as response:
                if call.aborted:
                    raise ClientDisconnected()
                if not body.get('stream'):
                    value = json.load(response)
                    events = decoder.feed(value['choices'][0]['text'], final=True)
                    message = {'role': 'assistant', 'content': ''.join(value for kind, value in events if kind == 'text') or None}
                    if decoder.calls:
                        message['tool_calls'] = decoder.calls
                    return self.json(200, {'id': value['id'], 'object': 'chat.completion', 'created': value['created'], 'model': value['model'], 'choices': [{'index': 0, 'message': message, 'finish_reason': 'tool_calls' if decoder.calls else value['choices'][0]['finish_reason']}], 'usage': value.get('usage')})
                try:
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                except OSError as error:
                    raise ClientDisconnected() from error
                self.close_connection = True
                streaming = True
                usage = None
                frame = None
                finish_reason = 'stop'
                saw_done = False
                saw_finish = False
                def send(value):
                    try:
                        self.wfile.write(('data: ' + compact(value) + '\n\n').encode())
                        self.wfile.flush()
                    except OSError as error:
                        raise ClientDisconnected() from error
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
                send_done = b'data: [DONE]\n\n'
                try:
                    self.wfile.write(send_done)
                    self.wfile.flush()
                except OSError as error:
                    raise ClientDisconnected() from error
        except (BrokenPipeError, ConnectionResetError, ClientDisconnected):
            # Closing the upstream response also cancels native generation.
            self.close_connection = True
        except Exception as error:
            if call is not None and call.aborted:
                # The client left; it needs no error reply.
                self.close_connection = True
                return
            if not body_read:
                # The request body was not consumed (oversized, invalid
                # Content-Length, timeout): keeping the connection alive would
                # parse the leftover bytes as the next request.
                self.close_connection = True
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
                    try:
                        self.json(400 if isinstance(error, (Refusal, ValueError)) else 502, value)
                    except OSError:
                        self.close_connection = True
        finally:
            if monitor is not None:
                monitor.stop()


class AdapterServer(ThreadingHTTPServer):
    """HTTP/1.1 front for the native engine.

    socketserver's default listen backlog is 5, so a concurrent connect burst
    can outrun accept() and be dropped/retried. Requests are short-lived
    (streaming answers close the connection), so a larger kernel backlog plus
    per-connection daemon threads keeps bursts smooth without a worker pool
    that would pin idle keep-alive connections.
    """
    daemon_threads = True
    request_queue_size = 256


ENGINE_ARG_LIMIT = 16  # Official server's `engine_extra_args` table size.


def expand_engine_args(command):
    """Translate the readable tail form `--engine-args A B C` into the repeated
    `--engine-arg A --engine-arg B` pairs the pinned official server parses.

    Everything after `--engine-args` is a value, so the group must be the last
    option of the native command. Commands that already use `--engine-arg`
    pass through untouched.
    """
    try:
        index = command.index('--engine-args')
    except ValueError:
        return command
    if command.count('--engine-args') > 1:
        raise ValueError('--engine-args may appear only once')
    values = command[index + 1:]
    if not values:
        raise ValueError('--engine-args requires at least one value')
    if len(values) > ENGINE_ARG_LIMIT:
        raise ValueError('Official HTTP server accepts at most 16 engine argument values')
    for value in values:
        if value in ('--engine-arg', '--engine-args'):
            raise ValueError('--engine-args values must not contain --engine-arg or --engine-args')
    expanded = []
    for value in values:
        expanded.extend(('--engine-arg', value))
    return command[:index] + expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--upstream-port', type=int, required=True)
    parser.add_argument('--tool-format', default='qwen3')
    parser.add_argument('--default-temperature', type=float, default=0)
    parser.add_argument('--model', default=None, help='Main GGUF path; sibling tokenizer template files or tokenizer.chat_template supply the chat template')
    parser.add_argument('--chat-template', default=None, help='External Jinja chat template file (highest precedence)')
    parser.add_argument('--dialects-dir', action='append', default=None, help='External dialect definition directory (repeatable)')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 0 <= args.default_temperature <= 2:
        parser.error('Default temperature must be finite and in 0..2')
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('Native engine command is required')
    try:
        command = expand_engine_args(command)
    except ValueError as error:
        parser.error(str(error))
    external_dirs = args.dialects_dir
    if external_dirs is None:
        external_dirs = tool_dialects._default_external_dirs()
    try:
        registry = tool_dialects.load_registry(external_dirs=external_dirs)
    except DialectError as error:
        parser.error(str(error))
    if args.tool_format not in registry:
        parser.error('argument --tool-format: invalid choice: %r (choose from %s)' % (
            args.tool_format, ', '.join(repr(name) for name in registry.names())))
    try:
        dialect = registry.resolve(args.tool_format, chat_template=args.chat_template, model_path=args.model)
    except DialectError as error:
        parser.error(str(error))
    print('[llm-asm-http] dialect=%s template=%s' % (dialect.id, dialect.template_source or 'structured'),
          file=sys.stderr, flush=True)
    parent = os.getpid()
    def death_signal():
        if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0 or os.getppid() != parent:
            os._exit(1)
    server = None
    child = None
    terminating = False
    def stop(signum, _frame):
        # First termination signal unwinds through the finally below; a second
        # one during cleanup must not interrupt killing the engine group.
        nonlocal terminating
        if terminating:
            return
        terminating = True
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        child = subprocess.Popen(command, start_new_session=True, preexec_fn=death_signal)
        server = AdapterServer((args.host, args.port), Handler)
        server.upstream = f'http://127.0.0.1:{args.upstream_port}'
        server.upstream_port = args.upstream_port
        server.dialect = dialect
        server.tool_format = dialect.id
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
        if child is not None:
            terminate_group(child)


def terminate_group(child, grace=5.0):
    """Stop the engine AND every backend worker in its process group.

    The child is a session leader (``start_new_session=True``), so workers it
    spawned share its process group. Waiting only on the direct child leaves
    those workers alive — and then a supervised respawn starts a second engine
    beside them holding GPU memory. Reap the child, then drain the group and
    escalate to SIGKILL if anything outlives the grace window.
    """
    pgid = child.pid
    if pgid is None:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


if __name__ == '__main__':
    main()
