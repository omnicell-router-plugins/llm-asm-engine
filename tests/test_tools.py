import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('tools', Path(__file__).resolve().parents[1] / 'llm-asm-http.py')
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)

class ToolTests(unittest.TestCase):
    def test_temperature_default_is_greedy_and_explicit_values_survive(self):
        source={'messages':[]}
        self.assertEqual(tools.generation_defaults(source)['temperature'],0)
        self.assertNotIn('temperature',source)
        self.assertEqual(tools.generation_defaults({'temperature':None})['temperature'],0)
        self.assertEqual(tools.generation_defaults({},0.7)['temperature'],0.7)
        self.assertEqual(tools.generation_defaults({'temperature':0.2},0.7)['temperature'],0.2)
        for value in [0,0.7,1,2]:
            self.assertEqual(tools.generation_defaults({'temperature':value})['temperature'],value)
        for value in [True,-1,3,float('nan'),float('inf')]:
            with self.assertRaises(tools.Refusal):tools.generation_defaults({'temperature':value})
    def test_stream_connection_disables_nagle(self):
        import socket, threading, urllib.request
        class Probe(tools.Handler):
            def do_GET(self):
                self.json(200, {'nodelay': self.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)})
        server=tools.ThreadingHTTPServer(('127.0.0.1',0),Probe)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(server.server_port)) as response:
                self.assertEqual(__import__('json').load(response)['nodelay'],1)
        finally: server.shutdown();server.server_close();thread.join()
    def test_generation_default_prevents_native_64_token_cutoff(self):
        source = {'messages': []}
        self.assertEqual(tools.generation_defaults(source)['max_tokens'], 2048)
        self.assertNotIn('max_tokens', source)
        self.assertEqual(tools.generation_defaults({'max_tokens': 32})['max_tokens'], 32)
        self.assertEqual(tools.generation_defaults({'max_completion_tokens': 128})['max_tokens'], 128)
        with self.assertRaises(tools.Refusal): tools.generation_defaults({'max_tokens': 32, 'max_completion_tokens': 64})
        with self.assertRaises(tools.Refusal): tools.generation_defaults({'max_tokens': 2049})
    def test_split_call(self):
        decoder = tools.ToolDecoder({'add'})
        result = []
        for char in '<tool_call>{"name":"add","arguments":{"x":2}}</tool_call>':
            result.extend(decoder.feed(char))
        result.extend(decoder.feed('', final=True))
        self.assertEqual(len(decoder.calls), 1)
        self.assertEqual(decoder.calls[0]['function']['arguments'], '{"x":2}')

    def test_fenced_example_is_text(self):
        value = '```xml\n<tool_call>{"name":"add","arguments":{}}</tool_call>\n```'
        decoder = tools.ToolDecoder({'add'})
        decoder.feed(value, final=True)
        self.assertEqual(decoder.calls, [])
        self.assertEqual(decoder.text, value)

    def test_invalid_calls_never_execute(self):
        for value in ['<tool_call>{', '<tool_call>{"name":"unknown","arguments":{}}</tool_call>']:
            with self.assertRaises(tools.Refusal):
                tools.ToolDecoder({'add'}).feed(value, final=True)

    def test_required_and_parallel_policy(self):
        with self.assertRaises(tools.Refusal):
            tools.ToolDecoder({'add'}, 'required').feed('hello', final=True)
        call = '<tool_call>{"name":"add","arguments":{}}</tool_call>\n'
        with self.assertRaises(tools.Refusal):
            tools.ToolDecoder({'add'}, parallel=False).feed(call + call, final=True)

    def test_prompt_preserves_schema_messages_and_result(self):
        body = {'tools': [{'type':'function','function':{'name':'add','description':'desc','parameters':{'type':'object'},'strict':False}}], 'messages': [
            {'role':'system','content':'FIRST'}, {'role':'user','content':'USER'},
            {'role':'assistant','content':None,'tool_calls':[{'id':'c1','type':'function','function':{'name':'add','arguments':'{"x":2}'}}]},
            {'role':'tool','tool_call_id':'c1','content':'RESULT'}, {'role':'system','content':'LAST'}]}
        prompt, *_ = tools.render_prompt(body)
        self.assertIn('"strict":false', prompt)
        self.assertIn('"parameters":{"type":"object"}', prompt)
        self.assertLess(prompt.index('FIRST'), prompt.index('USER'))
        self.assertLess(prompt.index('RESULT'), prompt.index('LAST'))
        body['tools'][0]['function']['strict'] = True
        with self.assertRaises(tools.Refusal): tools.render_prompt(body)

if __name__ == '__main__': unittest.main()
