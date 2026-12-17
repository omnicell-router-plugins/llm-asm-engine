import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('http_adapter',Path(__file__).resolve().parents[1]/'llm-asm-http.py')
adapter=importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)

class QwenXmlCodecTests(unittest.TestCase):
    def setUp(self):
        self.tool={'type':'function','function':{'name':'calculate','description':'计算','parameters':{'type':'object','properties':{'a':{'type':'integer'},'label':{'type':'string'},'options':{'type':'object'},'enabled':{'type':'boolean'}},'required':['a']}}}
        self.dialect=adapter.tool_adapter('qwen35')
        self.schemas=self.dialect.schemas_for([self.tool])

    def test_native_xml_fragmentation_and_argument_types(self):
        args={'a':17,'label':'42\n中文','options':{'items':[1,False,None]},'enabled':False}
        raw='<tool_call>\n'+self.dialect.serialize_call('calculate',args)+'\n</tool_call>'
        decoder=adapter.ToolDecoder({'calculate'},tool_format='qwen35',schemas=self.schemas)
        for char in raw: decoder.feed(char)
        decoder.feed('',final=True)
        self.assertEqual(__import__('json').loads(decoder.calls[0]['function']['arguments']),args)

    def test_prompt_and_history_use_native_dialect_without_reordering(self):
        body={'tools':[self.tool],'messages':[{'role':'system','content':'FIRST'},{'role':'user','content':'USER'},{'role':'assistant','content':None,'tool_calls':[{'id':'c1','type':'function','function':{'name':'calculate','arguments':'{"a":17}'}}]},{'role':'tool','tool_call_id':'c1','content':'42'},{'role':'system','content':'LAST'}]}
        prompt,*_=adapter.render_prompt(body,'qwen35')
        self.assertIn('<function=calculate>',prompt)
        self.assertIn('<parameter=a>\n17\n</parameter>',prompt)
        self.assertIn('"description":"计算"',prompt)
        self.assertLess(prompt.index('FIRST'),prompt.index('USER'))
        self.assertLess(prompt.index('<tool_response>'),prompt.index('LAST'))

    def test_mixed_string_unions_are_accepted_and_reserved_history_is_refused(self):
        self.tool['function']['parameters']['properties']['label']={'type':['string','null']}
        self.tool['function']['parameters']['properties']['workflow']={'anyOf':[{'type':'boolean'},{'type':'string'}]}
        prompt,*_=adapter.render_prompt({'tools':[self.tool],'messages':[{'role':'user','content':'hi'}]},'qwen35')
        self.assertIn('"anyOf":[{"type":"boolean"},{"type":"string"}]',prompt)
        schemas=self.dialect.schemas_for([self.tool])
        decoded=self.dialect.parse_call('<function=calculate><parameter=a>17</parameter><parameter=label>null</parameter><parameter=workflow>true</parameter></function>',schemas)
        self.assertEqual(decoded['arguments'],{'a':17,'label':None,'workflow':True})
        decoded=self.dialect.parse_call('<function=calculate><parameter=a>17</parameter><parameter=label>text</parameter><parameter=workflow>run.js</parameter></function>',schemas)
        self.assertEqual(decoded['arguments'],{'a':17,'label':'text','workflow':'run.js'})
        self.tool['function']['parameters']['properties']['label']={'type':'string'}
        with self.assertRaises(ValueError): self.dialect.serialize_call('calculate',{'label':'</parameter>'})
        self.tool['function']['parameters']['properties']['label']={'type':'unknown'}
        with self.assertRaises(adapter.Refusal): adapter.render_prompt({'tools':[self.tool],'messages':[{'role':'user','content':'hi'}]},'qwen35')
    def test_invalid_duplicate_unknown_and_nonfinite_arguments_are_refused(self):
        for inner in ['<parameter=a>17</parameter><parameter=a>18</parameter>','<parameter=unknown>x</parameter>','<parameter=a>true</parameter>','<parameter=a>NaN</parameter>']:
            with self.assertRaises(adapter.Refusal):
                adapter.ToolDecoder({'calculate'},tool_format='qwen35',schemas=self.schemas).feed('<tool_call><function=calculate>'+inner+'</function></tool_call>',final=True)

if __name__=='__main__': unittest.main()
