"""Built-in vs external dialect/template sources: data-driven resources, no
environment dependency, GGUF chat-template loading and fail-closed startup."""
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request

PLUGIN = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('adapter', PLUGIN / 'llm-asm-http.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)

TOOL = {
    'type': 'function',
    'function': {
        'name': 'calculate',
        'description': '计算',
        'parameters': {'type': 'object', 'properties': {'a': {'type': 'integer'}}, 'required': ['a']},
    },
}


def body(tools=True):
    value = {
        'messages': [
            {'role': 'user', 'content': 'U'},
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': 'c1', 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{"a":1}'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'R'},
        ],
    }
    if tools:
        value['tools'] = [TOOL]
    return value


def _u32(value):
    return struct.pack('<I', value)


def _u64(value):
    return struct.pack('<Q', value)


def _kv_string(key, value):
    key = key.encode()
    value = value.encode()
    return _u64(len(key)) + key + _u32(8) + _u64(len(value)) + value


def gguf_bytes(kvs):
    out = bytearray(b'GGUF' + _u32(3) + _u64(0) + _u64(len(kvs)))
    for kind, key, value in kvs:
        if kind == 'string':
            out += _kv_string(key, value)
        elif kind == 'u32-array':
            key = key.encode()
            out += _u64(len(key)) + key + _u32(9) + _u32(4) + _u64(len(value))
            out += b''.join(_u32(item) for item in value)
    return bytes(out)


class BuiltinResourceTests(unittest.TestCase):
    def test_registry_and_templates_come_from_bundled_resources(self):
        registry = adapter.default_registry()
        self.assertEqual(registry.names(), ['qwen3', 'qwen35', 'qwen4', 'none'])
        self.assertEqual(adapter.tool_adapter('qwen4').template_source, 'builtin')
        self.assertIsNone(adapter.tool_adapter('qwen3').template_source)
        self.assertIsNone(adapter.tool_adapter('qwen35').template_source)
        for name in ('qwen3', 'qwen35', 'qwen4', 'none'):
            self.assertTrue((PLUGIN / 'dialects' / (name + '.json')).is_file())
        self.assertTrue((PLUGIN / 'dialects' / 'templates' / 'qwen4.jinja').is_file())

    def test_vendored_jinja_is_used_without_environment_packages(self):
        location = Path(adapter.tool_dialects.jinja2.__file__).resolve()
        self.assertTrue(str(location).startswith(str((PLUGIN / 'vendor').resolve())))
        self.assertTrue((PLUGIN / 'vendor' / 'markupsafe' / '__init__.py').is_file())

    def test_model_family_prompts_and_tags_are_not_hardcoded_in_python(self):
        needles = ['# Tools', 'Reasoning effort is set to off.', '<tool_call>',
                   '<function=example_function_name>', '<|im_start|>', '<think>']
        for name in ('llm-asm-http.py', 'qwen_xml_codec.py', 'tool_dialects.py', 'gguf_meta.py'):
            source = (PLUGIN / name).read_text(encoding='utf-8')
            for needle in needles:
                with self.subTest(file=name, needle=needle):
                    self.assertNotIn(needle, source)


class ExternalSourceTests(unittest.TestCase):
    def test_external_dialect_directory_overrides_and_adds_dialects(self):
        with tempfile.TemporaryDirectory() as tmp:
            override = {
                'id': 'qwen3',
                'extends': 'qwen3',
                'toolsTemplate': 'CUSTOM TOOLS\n{tools}',
            }
            (Path(tmp) / 'qwen3.json').write_text(json.dumps(override), encoding='utf-8')
            clone = {'id': 'myqwen4', 'extends': 'qwen4'}
            (Path(tmp) / 'myqwen4.json').write_text(json.dumps(clone), encoding='utf-8')
            registry = adapter.tool_dialects.load_registry(external_dirs=[tmp])
            prompt, *_ = adapter.render_prompt(body(), 'qwen3', registry=registry)
            self.assertIn('CUSTOM TOOLS', prompt)
            self.assertEqual(adapter.default_registry().get('qwen3').spec['toolsTemplate'][:5], '# Too')
            self.assertIn('myqwen4', registry.names())
            cloned = registry.get('myqwen4')
            self.assertEqual(cloned.template_source, 'builtin')
            prompt, *_ = adapter.render_prompt(body(), 'myqwen4', registry=registry)
            self.assertIn('<function=calculate>', prompt)

    def test_external_chat_template_file_overrides_and_reports_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / 'custom.jinja'
            template.write_text('EXT {{ messages[0].content }} tools={{ tools | length }}', encoding='utf-8')
            registry = adapter.default_registry()
            dialect = registry.resolve('qwen3', chat_template=str(template))
            self.assertEqual(dialect.template_source, 'external-file')
            prompt, *_ = adapter.render_prompt(body(), dialect, registry=registry)
            self.assertEqual(prompt, 'EXT U tools=1')
            with self.assertRaises(adapter.tool_dialects.DialectError):
                registry.resolve('qwen3', chat_template=str(Path(tmp) / 'missing.jinja'))
            broken = Path(tmp) / 'broken.jinja'
            broken.write_text('{% if %}', encoding='utf-8')
            with self.assertRaises(adapter.tool_dialects.DialectError):
                registry.resolve('qwen3', chat_template=str(broken))

    def test_gguf_chat_template_is_read_without_third_party_dependencies(self):
        template = 'MODEL {{ messages[0].content }} n={{ tools | length }}'
        payload = gguf_bytes([
            ('string', 'general.architecture', 'qwen4exp'),
            ('u32-array', 'tokenizer.ggml.token_type', [1, 2, 3, 4]),
            ('string', 'tokenizer.chat_template', template),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / 'model-00001-of-00002.gguf'
            gguf.write_bytes(payload)
            self.assertEqual(adapter.tool_dialects.gguf_meta.read_chat_template(str(gguf)), template)
            registry = adapter.default_registry()
            dialect = registry.resolve('qwen4', model_path=str(gguf))
            self.assertEqual(dialect.template_source, 'external-gguf')
            prompt, *_ = adapter.render_prompt(body(), dialect, registry=registry)
            self.assertEqual(prompt, 'MODEL U n=1')
            bare = Path(tmp) / 'bare.gguf'
            bare.write_bytes(gguf_bytes([('string', 'general.architecture', 'qwen4exp')]))
            fallback = registry.resolve('qwen4', model_path=str(bare))
            self.assertEqual(fallback.template_source, 'builtin')
            bad = Path(tmp) / 'bad.gguf'
            bad.write_bytes(b'not a gguf file')
            with self.assertRaises(adapter.tool_dialects.DialectError):
                registry.resolve('qwen4', model_path=str(bad))
            with self.assertRaises(adapter.tool_dialects.gguf_meta.GgufError):
                adapter.tool_dialects.gguf_meta.read_chat_template(str(bad))
            structured = registry.resolve('qwen3', model_path=str(gguf))
            self.assertIsNone(structured.template_source)

    def test_model_directory_tokenizer_files_take_precedence(self):
        gguf_template = 'GGUF {{ messages[0].content }}'
        payload = gguf_bytes([('string', 'tokenizer.chat_template', gguf_template)])
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            quant = repo / 'UD-IQ4_XS'
            quant.mkdir()
            gguf = quant / 'model-00001-of-00002.gguf'
            gguf.write_bytes(payload)
            registry = adapter.default_registry()
            # Repo-root tokenizer_config.json is found from the nested quant dir.
            (repo / 'tokenizer_config.json').write_text(json.dumps({
                'chat_template': [{'name': 'default', 'template': 'CONFIG {{ messages[0].content }} n={{ tools | length }}'}],
            }), encoding='utf-8')
            dialect = registry.resolve('qwen4', model_path=str(gguf))
            self.assertEqual(dialect.template_source, 'external-dir')
            prompt, *_ = adapter.render_prompt(body(), dialect, registry=registry)
            self.assertEqual(prompt, 'CONFIG U n=1')
            # chat_template.jinja outranks tokenizer_config.json.
            (repo / 'chat_template.jinja').write_text('JINJA {{ messages[0].content }} n={{ tools | length }}', encoding='utf-8')
            dialect = registry.resolve('qwen4', model_path=str(gguf))
            self.assertEqual(dialect.template_source, 'external-dir')
            prompt, *_ = adapter.render_prompt(body(), dialect, registry=registry)
            self.assertEqual(prompt, 'JINJA U n=1')
            # An explicit --chat-template still wins over the directory.
            explicit = repo / 'explicit.jinja'
            explicit.write_text('EXPLICIT {{ messages[0].content }}', encoding='utf-8')
            dialect = registry.resolve('qwen4', chat_template=str(explicit), model_path=str(gguf))
            self.assertEqual(dialect.template_source, 'external-file')
            # tokenizer/ subdirectory is also scanned; malformed JSON falls through.
            (repo / 'chat_template.jinja').unlink()
            (repo / 'tokenizer_config.json').write_text('{broken', encoding='utf-8')
            tokenizer_dir = repo / 'tokenizer'
            tokenizer_dir.mkdir()
            (tokenizer_dir / 'tokenizer_config.json').write_text(
                json.dumps({'chat_template': 'SUBDIR {{ messages[0].content }} n={{ tools | length }}'}), encoding='utf-8')
            dialect = registry.resolve('qwen4', model_path=str(gguf))
            self.assertEqual(dialect.template_source, 'external-dir')
            prompt, *_ = adapter.render_prompt(body(), dialect, registry=registry)
            self.assertEqual(prompt, 'SUBDIR U n=1')
            # Without any usable sibling file the GGUF template is used.
            (tokenizer_dir / 'tokenizer_config.json').write_text('{broken', encoding='utf-8')
            dialect = registry.resolve('qwen4', model_path=str(gguf))
            self.assertEqual(dialect.template_source, 'external-gguf')

    def test_resolved_external_dialect_is_reported_by_capabilities(self):
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / 'custom.jinja'
            template.write_text('EXT {{ messages[0].content }}', encoding='utf-8')
            dialect = adapter.default_registry().resolve('qwen4', chat_template=str(template))
            server = adapter.ThreadingHTTPServer(('127.0.0.1', 0), adapter.Handler)
            server.dialect = dialect
            server.default_temperature = 0
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(f'http://127.0.0.1:{server.server_port}/ocr-llm-asm/capabilities', timeout=5) as response:
                    value = json.load(response)
                self.assertEqual(value['templateSource'], 'external-file')
                self.assertEqual(value['format'], 'qwen4')
            finally:
                server.shutdown()
                server.server_close()

    def test_cli_fails_closed_on_missing_template_or_dialects_dir(self):
        env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
        base = [sys.executable, '-B', str(PLUGIN / 'llm-asm-http.py'),
                '--port', '0', '--upstream-port', '0']
        result = subprocess.run(base + ['--tool-format', 'qwen4', '--chat-template', 'missing-template.jinja', '--', 'true'],
                                capture_output=True, text=True, timeout=15, env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn('Cannot read chat template', result.stderr)
        result = subprocess.run(base + ['--tool-format', 'qwen4', '--dialects-dir', 'missing-dialects-dir', '--', 'true'],
                                capture_output=True, text=True, timeout=15, env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn('Dialects directory does not exist', result.stderr)


if __name__ == '__main__':
    unittest.main()
