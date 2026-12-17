import importlib.util
import json
from pathlib import Path
import unittest

THINK_O, THINK_C = '<think' + '>', '</think' + '>'

spec = importlib.util.spec_from_file_location('http_adapter', Path(__file__).resolve().parents[1] / 'llm-asm-http.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class Qwen4ToolsTests(unittest.TestCase):
    def setUp(self):
        self.tool = {
            'type': 'function',
            'function': {
                'name': 'calculate',
                'description': '计算',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'a': {'type': 'integer'},
                        'label': {'type': 'string'},
                        'options': {'type': 'object'},
                        'enabled': {'type': 'boolean'},
                    },
                    'required': ['a'],
                },
            },
        }
        self.dialect = adapter.tool_adapter('qwen4')
        self.schemas = self.dialect.schemas_for([self.tool])

    def test_prompt_matches_qwen4_template_exactly(self):
        body = {
            'tools': [self.tool],
            'messages': [
                {'role': 'system', 'content': 'FIRST'},
                {'role': 'user', 'content': 'USER'},
                {
                    'role': 'assistant',
                    'content': ' THINK ',
                    'tool_calls': [
                        {'id': 'c1', 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{"a":17,"label":"42","options":{"items":[1,false,null]},"enabled":false}'}},
                    ],
                },
                {'role': 'tool', 'tool_call_id': 'c1', 'content': '42'},
                {'role': 'system', 'content': 'LAST'},
            ],
        }
        prompt, names, mode, forced, parallel = adapter.render_prompt(body, 'qwen4')
        self.assertEqual((names, mode, forced, parallel), ({'calculate'}, 'auto', None, True))
        expected = (
            '<|im_start|>system\nReasoning effort is set to off.\n\n'
            '# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
            'You are provided with function signatures within <tools></tools> XML tags:\n'
            '<tools>\n' + adapter.compact(self.tool) + '\n</tools>\n\n'
            'If you choose to call a function, use exactly this format:\n'
            '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>'
            '<|im_end|>\n'
            '<|im_start|>system\nFIRST<|im_end|>\n'
            '<|im_start|>user\nUSER<|im_end|>\n'
            '<|im_start|>assistant\n' + THINK_O + THINK_C + 'THINK'
            '<tool_call>\n<function=calculate>\n'
            '<parameter=a>\n17\n</parameter>\n'
            '<parameter=label>\n42\n</parameter>\n'
            '<parameter=options>\n{"items":[1,false,null]}\n</parameter>\n'
            '<parameter=enabled>\nfalse\n</parameter>\n'
            '</function>\n</tool_call><|im_end|>\n'
            '<|im_start|>tool\n42\n<|im_end|>\n'
            '<|im_start|>system\nLAST<|im_end|>\n'
            '<|im_start|>assistant\n' + THINK_O + THINK_C
        )
        self.assertEqual(prompt, expected)

    def test_qwen4_inline_call_after_narration_is_decoded(self):
        args = {'a': 17, 'label': '42', 'options': {}, 'enabled': False}
        raw = 'Simple task. Let\'s execute it.<tool_call>\n' + self.dialect.serialize_call('calculate', args) + '\n</tool_call>'
        decoder = adapter.ToolDecoder({'calculate'}, tool_format='qwen4', schemas=self.schemas)
        decoder.feed(raw, final=True)
        self.assertEqual(decoder.text, "Simple task. Let's execute it.")
        self.assertEqual(len(decoder.calls), 1)
        self.assertEqual(json.loads(decoder.calls[0]['function']['arguments']), args)

    def test_qwen4_decodes_typed_xml_calls_streamed(self):
        args = {'a': 17, 'label': '42\n中文', 'options': {'items': [1, False, None]}, 'enabled': False}
        raw = 'thoughts\n<tool_call>\n' + self.dialect.serialize_call('calculate', args) + '\n</tool_call>'
        decoder = adapter.ToolDecoder({'calculate'}, tool_format='qwen4', schemas=self.schemas)
        events = []
        for char in raw:
            events.extend(decoder.feed(char))
        events.extend(decoder.feed('', final=True))
        self.assertEqual(decoder.text, 'thoughts\n')
        self.assertEqual(''.join(value for kind, value in events if kind == 'text'), 'thoughts\n')
        self.assertEqual(len(decoder.calls), 1)
        self.assertEqual(decoder.calls[0]['function']['name'], 'calculate')
        self.assertEqual(json.loads(decoder.calls[0]['function']['arguments']), args)
        self.assertEqual(decoder.calls[0]['type'], 'function')
        self.assertTrue(decoder.calls[0]['id'].startswith('call_'))

    def test_qwen4_accepts_mixed_string_unions_and_refuses_reserved_history_before_generation(self):
        self.tool['function']['parameters']['properties']['label'] = {'type': ['string', 'null']}
        prompt, *_ = adapter.render_prompt({'tools': [self.tool], 'messages': [{'role': 'user', 'content': 'hi'}]}, 'qwen4')
        self.assertIn('"type":["string","null"]', prompt)
        self.tool['function']['parameters']['properties']['label'] = {'type': 'string'}
        for bad in ['</parameter>', '</function>', '</tool_call>']:
            with self.assertRaises(ValueError):
                self.dialect.serialize_call('calculate', {'label': bad})
        # Unsupported parameter/role/call-id checks all fail before upstream work.
        with self.assertRaises(adapter.Refusal):
            adapter.render_prompt({'tools': [self.tool], 'messages': [{'role': 'tool', 'tool_call_id': 'missing', 'content': 'x'}]}, 'qwen4')
        with self.assertRaises(adapter.Refusal):
            adapter.render_prompt({'tools': [self.tool], 'messages': [{'role': 'function', 'content': 'x'}]}, 'qwen4')

    def test_qwen4_empty_tools_keeps_reasoning_lead_and_exact_prefix(self):
        prompt, *_ = adapter.render_prompt({
            'messages': [
                {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{"a":1}'}}]},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': '1'},
            ],
        }, 'qwen4')
        self.assertEqual(prompt, (
            '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
            '<|im_start|>assistant\n' + THINK_O + THINK_C +
            '<tool_call>\n<function=calculate>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>\n'
            '<|im_start|>tool\n1\n<|im_end|>\n'
            '<|im_start|>assistant\n' + THINK_O + THINK_C
        ))

    def test_qwen4_multiple_calls_and_parallel_choice_are_enforced(self):
        first = self.dialect.serialize_call('calculate', {'a': 1})
        second = self.dialect.serialize_call('calculate', {'a': 2})
        raw = '<tool_call>\n' + first + '\n</tool_call><tool_call>\n' + second + '\n</tool_call>'
        decoder = adapter.ToolDecoder({'calculate'}, tool_format='qwen4', schemas=self.schemas)
        events = decoder.feed(raw, final=True)
        self.assertEqual([kind for kind, _ in events], ['call', 'call'])
        self.assertEqual([json.loads(call['function']['arguments']) for call in decoder.calls], [{'a': 1}, {'a': 2}])
        with self.assertRaises(adapter.Refusal):
            adapter.ToolDecoder({'calculate'}, parallel=False, tool_format='qwen4', schemas=self.schemas).feed(raw, final=True)
        with self.assertRaises(adapter.Refusal):
            adapter.ToolDecoder({'calculate'}, mode='none', tool_format='qwen4', schemas=self.schemas).feed(raw, final=True)
        with self.assertRaises(adapter.Refusal):
            adapter.ToolDecoder({'calculate'}, mode='required', tool_format='qwen4', schemas=self.schemas).feed('plain text', final=True)

    def test_qwen4_orders_tool_results_by_preceding_call_order_with_fallback(self):
        calls = [
            {'id': 'c1', 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{"a":1}'}},
            {'id': 'c2', 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{"a":2}'}},
        ]
        prompt, *_ = adapter.render_prompt({
            'tools': [self.tool],
            'messages': [
                {'role': 'user', 'content': 'USER'},
                {'role': 'assistant', 'content': None, 'tool_calls': calls},
                {'role': 'tool', 'tool_call_id': 'c2', 'content': 'SECOND'},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': 'FIRST'},
            ],
        }, 'qwen4')
        self.assertLess(prompt.index('<|im_start|>tool\nFIRST'), prompt.index('<|im_start|>tool\nSECOND'))

        # A later assistant turn without tool_calls leaves the template's call
        # list empty, so an older id run keeps input order (never dropped).
        fallback, *_ = adapter.render_prompt({
            'tools': [self.tool],
            'messages': [
                {'role': 'assistant', 'content': None, 'tool_calls': calls},
                {'role': 'assistant', 'content': 'PLAIN'},
                {'role': 'tool', 'tool_call_id': 'c2', 'content': 'SECOND'},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': 'FIRST'},
            ],
        }, 'qwen4')
        self.assertLess(fallback.index('<|im_start|>tool\nSECOND'), fallback.index('<|im_start|>tool\nFIRST'))


if __name__ == '__main__':
    unittest.main()
