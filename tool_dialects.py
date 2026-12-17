"""Declarative tool-dialect registry (built-in resources + external overrides).

Dialect definitions live in ``dialects/*.json`` (built-in, shipped with the
plugin) and may be overridden or extended by directories supplied at startup
(``--dialects-dir`` / ``OCR_LLM_ASM_DIALECTS_DIR``). Prompt templates can be:

* built-in: a dialect's bundled Jinja ``chatTemplate`` or its declarative
  structured ``frame`` templates;
* external: ``--chat-template FILE``, tokenizer files shipped beside the
  model (``chat_template.jinja`` / ``chat_template.json`` /
  ``tokenizer_config.json``), or the model's own GGUF
  ``tokenizer.chat_template`` (pure-stdlib reader in ``gguf_meta.py``).

Jinja2 and MarkupSafe are vendored under ``vendor/`` so no environment
pre-installation is required.
"""
import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _entry in (_HERE, _HERE / 'vendor'):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import jinja2  # noqa: E402  (vendored)
from jinja2 import nodes  # noqa: E402
from jinja2.ext import Extension  # noqa: E402

import gguf_meta  # noqa: E402
import qwen_xml_codec  # noqa: E402

DEFAULT_DIALECTS_DIR = _HERE / 'dialects'
_ENV_DIALECTS = 'OCR_LLM_ASM_DIALECTS_DIR'


class DialectError(ValueError):
    pass


class _GenerationExtension(Extension):
    """Accept Hugging Face's ``{% generation %}`` block as transparent output."""
    tags = {'generation'}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
        return nodes.CallBlock(self.call_method('_render'), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def _raise_template(message):
    raise DialectError(str(message))


_TEMPLATE_FILE_NAMES = ('chat_template.jinja', 'chat_template.json', 'tokenizer_config.json')


def _template_from_config(path):
    """Read ``chat_template`` from an HF-style JSON file; None when unusable."""
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    value = data.get('chat_template') if isinstance(data, dict) else None
    if isinstance(value, str):
        return value if value.strip() else None
    if isinstance(value, list):
        candidates = [entry for entry in value
                      if isinstance(entry, dict) and isinstance(entry.get('template'), str) and entry['template'].strip()]
        for entry in candidates:
            if entry.get('name') == 'default':
                return entry['template']
        return candidates[0]['template'] if candidates else None
    return None


def _read_directory_template(model_path):
    """Find a chat template shipped beside the model file (HF snapshot layout).

    Checks the model's directory, its parent (a repo may keep weights in a
    quant subfolder), and a ``tokenizer/`` subdirectory under either, in that
    order. ``chat_template.jinja`` wins over JSON config files; malformed JSON
    is ignored so a damaged unrelated config does not mask the GGUF template.
    """
    model = Path(model_path)
    directories = []
    for directory in (model.parent, model.parent.parent):
        directories.extend((directory, directory / 'tokenizer'))
    seen = set()
    for directory in directories:
        try:
            key = directory.resolve()
        except OSError:
            key = directory
        if key in seen or not directory.is_dir():
            continue
        seen.add(key)
        for name in _TEMPLATE_FILE_NAMES:
            candidate = directory / name
            if not candidate.is_file():
                continue
            if name.endswith('.jinja'):
                try:
                    text = candidate.read_text(encoding='utf-8')
                except OSError:
                    continue
                if text.strip():
                    return text, str(candidate)
            else:
                text = _template_from_config(candidate)
                if text:
                    return text, str(candidate)
    return None, None


def _jinja_environment(common):
    env = jinja2.Environment(extensions=[_GenerationExtension], autoescape=False)
    dumps = (common.get('jinja') or {}).get('jsonDumps') or {}
    policy = {}
    for key in ('sort_keys', 'ensure_ascii', 'indent'):
        if key in dumps:
            policy[key] = dumps[key]
    if 'separators' in dumps:
        policy['separators'] = tuple(dumps['separators'])
    if policy:
        env.policies['json.dumps_kwargs'] = policy
    return env


def qwen4_tool_order(messages):
    """Order consecutive text-only tool results by recent assistant call ids."""
    ordered = []
    pending = []
    call_ids = []
    unresolved = False

    def flush():
        nonlocal pending, unresolved
        if unresolved:
            ordered.extend(message for _, message in pending)
        else:
            ordered.extend(message for _, message in sorted(pending, key=lambda item: item[0]))
        pending = []
        unresolved = False

    for message in list(messages) + [None]:
        if isinstance(message, dict) and message.get('role') == 'tool':
            content = message.get('content')
            cid = message.get('tool_call_id')
            position = None
            if (content is None or isinstance(content, str)) and cid is not None:
                key = str(cid)
                if key in call_ids:
                    position = call_ids.index(key)
            if position is None:
                unresolved = True
                pending.append((0, message))
            else:
                pending.append((position, message))
            continue
        flush()
        if message is None:
            break
        if isinstance(message, dict) and message.get('role') == 'assistant':
            call_ids = []
            calls = message.get('tool_calls') or []
            if isinstance(calls, list):
                for call in calls:
                    if isinstance(call, dict) and call.get('id') is not None:
                        call_ids.append(str(call['id']))
        ordered.append(message)
    return ordered


class Dialect:
    """One tool dialect: codec, call codec, ordering and template rendering."""

    def __init__(self, spec, common, origin, template_text=None, template_source=None, env=None):
        self.spec = spec
        self.common = common
        self.origin = Path(origin) if origin is not None else None
        self.id = spec['id']
        self.template_text = template_text
        self.template_source = template_source  # builtin | external-file | external-gguf | None
        self._template = env.from_string(template_text) if template_text is not None else None
        self._env = env

    @property
    def function_tools(self):
        return bool(self.spec.get('functionTools', False))

    @property
    def codec(self):
        return self.spec.get('codec')

    @property
    def inline_calls(self):
        call = self.spec.get('call') or {}
        return bool(call.get('inline', False))

    @property
    def call_open(self):
        return self._call_field('open')

    @property
    def call_close(self):
        return self._call_field('close')

    def _call_field(self, name):
        call = self.spec.get('call')
        if not self.function_tools or not isinstance(call, dict) or not isinstance(call.get(name), str) or not call[name]:
            raise DialectError('Dialect %r has no call delimiter %r' % (self.id, name))
        return call[name]

    def template(self, key):
        templates = self.common.get('templates') or {}
        value = templates.get(key)
        if not isinstance(value, str):
            raise DialectError('Dialect configuration lacks template %r' % key)
        return value

    def frame(self, key):
        frame = self.spec.get('frame')
        if not isinstance(frame, dict) or key not in frame:
            raise DialectError('Dialect %r lacks frame field %r' % (self.id, key))
        return frame[key]

    @property
    def allow_model_template(self):
        return bool(self.spec.get('allowModelTemplate', False))

    @property
    def template_vars(self):
        return dict(self.spec.get('templateVars') or {})

    def schemas_for(self, tools):
        if not self.function_tools:
            return None
        if self.codec == 'json':
            return None
        if self.codec == 'qwen-xml':
            return qwen_xml_codec.schemas_for(tools)
        if self.codec == 'none':
            return None
        raise DialectError('Dialect %r uses unknown codec %r' % (self.id, self.codec))

    def serialize_call(self, name, arguments):
        if not self.function_tools:
            raise DialectError('Dialect %r does not support function tools' % self.id)
        if self.codec == 'json':
            return json.dumps({'name': name, 'arguments': arguments}, ensure_ascii=False, separators=(',', ':'))
        if self.codec == 'qwen-xml':
            tags = self.spec.get('xml')
            return qwen_xml_codec.serialize_call(name, arguments, tags, reserved=(self.call_close,))
        raise DialectError('Dialect %r uses unknown codec %r' % (self.id, self.codec))

    def parse_call(self, raw, schemas):
        if self.codec == 'json':
            return json.loads(raw)
        if self.codec == 'qwen-xml':
            return qwen_xml_codec.parse_call(raw, schemas, self.spec.get('xml'))
        raise DialectError('Dialect %r uses unknown codec %r' % (self.id, self.codec))

    def order_messages(self, messages):
        ordering = self.spec.get('ordering')
        if ordering in (None, '', 'none'):
            return messages
        if ordering == 'tool-call-id':
            return qwen4_tool_order(messages)
        raise DialectError('Dialect %r uses unknown message ordering %r' % (self.id, ordering))

    def render_template(self, messages, tools):
        if self._template is None:
            raise DialectError('Dialect %r has no chat template' % self.id)
        context = dict(self.template_vars)
        context.update({
            'messages': messages,
            'tools': tools,
            'add_generation_prompt': True,
            'raise_exception': _raise_template,
        })
        try:
            return self._template.render(**context)
        except DialectError:
            raise
        except Exception as error:
            raise DialectError('Chat template failed for dialect %r: %s' % (self.id, error)) from error

    def with_template_text(self, text, source):
        if not self.function_tools:
            raise DialectError('Dialect %r does not support function tools' % self.id)
        compiled = self._copy()
        compiled.template_text = text
        compiled.template_source = source
        try:
            compiled._template = compiled._env.from_string(text)
            compiled.render_template([{'role': 'user', 'content': 'ping'}], [])
        except DialectError:
            raise
        except Exception as error:
            raise DialectError('Invalid chat template (%s): %s' % (source, error)) from error
        return compiled

    def _copy(self):
        return Dialect(self.spec, self.common, self.origin, self.template_text, self.template_source, self._env)


class DialectRegistry:
    def __init__(self, dialects, order, common):
        self._dialects = dialects
        self._order = list(order)
        self.common = common

    def names(self):
        return list(self._order)

    def __contains__(self, name):
        return isinstance(name, str) and name in self._dialects

    def get(self, name):
        if not isinstance(name, str) or name not in self._dialects:
            raise DialectError('Unsupported tool format: ' + str(name))
        return self._dialects[name]

    def resolve(self, name, chat_template=None, model_path=None):
        """Resolve a dialect and apply an external template override when given."""
        dialect = self.get(name)
        if chat_template:
            try:
                text = Path(chat_template).read_text(encoding='utf-8')
            except OSError as error:
                raise DialectError('Cannot read chat template %s: %s' % (chat_template, error)) from error
            return dialect.with_template_text(text, 'external-file')
        if model_path and dialect.allow_model_template and dialect.function_tools:
            text, origin = _read_directory_template(model_path)
            if text:
                return dialect.with_template_text(text, 'external-dir')
            try:
                template = gguf_meta.read_chat_template(model_path)
            except OSError as error:
                raise DialectError('Cannot read model template from %s: %s' % (model_path, error)) from error
            except gguf_meta.GgufError as error:
                raise DialectError('Cannot read model template from %s: %s' % (model_path, error)) from error
            if template:
                return dialect.with_template_text(template, 'external-gguf')
        return dialect


def _validate_spec(spec, origin):
    where = str(origin / (spec.get('id', '?') + '.json')) if origin is not None else 'dialect'
    if not isinstance(spec, dict) or not isinstance(spec.get('id'), str) or not spec['id']:
        raise DialectError('Dialect definition needs a nonempty string id: ' + where)
    if not isinstance(spec.get('functionTools'), bool):
        raise DialectError('Dialect %r needs boolean functionTools' % spec['id'])
    codec = spec.get('codec')
    if spec['functionTools']:
        if codec not in ('json', 'qwen-xml'):
            raise DialectError('Dialect %r needs codec json or qwen-xml' % spec['id'])
        call = spec.get('call')
        if not isinstance(call, dict) or not isinstance(call.get('open'), str) or not call['open'] \
                or not isinstance(call.get('close'), str) or not call['close']:
            raise DialectError('Dialect %r needs call.open and call.close' % spec['id'])
        if codec == 'qwen-xml':
            xml = spec.get('xml')
            for key in ('functionOpen', 'functionClose', 'functionEnd', 'parameterOpen', 'parameterClose', 'parameterEnd'):
                if not isinstance(xml, dict) or not isinstance(xml.get(key), str) or not xml[key]:
                    raise DialectError('Dialect %r needs xml.%s' % (spec['id'], key))
        if not spec.get('chatTemplate') and not isinstance(spec.get('frame'), dict):
            raise DialectError('Dialect %r needs either chatTemplate or a structured frame' % spec['id'])
    elif codec not in (None, 'none'):
        raise DialectError('Dialect %r with functionTools=false cannot use codec %r' % (spec['id'], codec))


def _load_specs(directory, specs, origins, order):
    directory = Path(directory)
    if not directory.is_dir():
        raise DialectError('Dialects directory does not exist: ' + str(directory))
    for file in sorted(directory.glob('*.json')):
        if file.name == 'common.json':
            continue
        try:
            data = json.loads(file.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise DialectError('Cannot read dialect definition %s: %s' % (file, error)) from error
        origin = directory
        if isinstance(data, dict) and data.get('extends'):
            base = specs.get(data['extends'])
            if base is None:
                raise DialectError('Dialect %s extends unknown dialect %r' % (file, data['extends']))
            merged = dict(base['spec'])
            merged.update({key: value for key, value in data.items() if key != 'extends'})
            if 'chatTemplate' not in data:
                origin = base['origin']
            data = merged
        _validate_spec(data, directory)
        did = data['id']
        specs[did] = {'spec': data, 'origin': origin}
        if did not in order:
            order.append(did)


def load_registry(builtin_dir=None, external_dirs=()):
    """Load built-in dialect resources, then overlay external directories."""
    builtin = Path(builtin_dir or DEFAULT_DIALECTS_DIR)
    try:
        common = json.loads((builtin / 'common.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise DialectError('Cannot read common dialect configuration: %s' % error) from error
    for key in ('policyControls', 'templates'):
        if not isinstance(common.get(key), dict):
            raise DialectError('common.json needs object %r' % key)
    env = _jinja_environment(common)
    specs = {}
    origins = {}
    order = []
    _load_specs(builtin, specs, origins, order)
    for directory in external_dirs:
        if directory:
            _load_specs(directory, specs, origins, order)
    preferred = common.get('dialectOrder') or []
    if isinstance(preferred, list):
        ordered = [name for name in preferred if name in order]
        order = ordered + [name for name in order if name not in ordered]
    dialects = {}
    for did in order:
        spec = specs[did]['spec']
        origin = specs[did]['origin']
        template_text = None
        source = None
        rel = spec.get('chatTemplate')
        if rel:
            path = Path(rel)
            if not path.is_absolute():
                path = origin / path
            try:
                template_text = path.read_text(encoding='utf-8')
            except OSError as error:
                raise DialectError('Dialect %r cannot read its built-in chatTemplate %s: %s' % (did, path, error)) from error
            source = 'builtin'
        dialect = Dialect(spec, common, origin, template_text, source, env)
        if template_text is not None:
            try:
                dialect.render_template([{'role': 'user', 'content': 'ping'}], [])
            except DialectError:
                raise
        dialects[did] = dialect
    return DialectRegistry(dialects, order, common)


def _default_external_dirs():
    raw = os.environ.get(_ENV_DIALECTS, '')
    return [part for part in raw.split(os.pathsep) if part]


def default_registry():
    return load_registry(external_dirs=_default_external_dirs())
