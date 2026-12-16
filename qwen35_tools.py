"""Qwen3.5's native XML function dialect, independent of model size.

No XML entity expansion: the training template uses literal delimiter text.
Ambiguous top-level string unions cannot carry lossless type information.
"""
import json
import re

PROMPT = '''# Tools

You have access to the following functions:

<tools>
{tools}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:
<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
</function>
</tool_call>

Function calls MUST follow this format. Required parameters MUST be specified.
If no function call is needed, answer normally.'''


def types_of(schema, root, depth=0):
    if depth>16 or not isinstance(schema,dict): raise ValueError('Unsupported recursive or malformed tool parameter schema')
    seen=set()
    while '$ref' in schema:
        ref=schema['$ref']
        if not isinstance(ref,str) or not ref.startswith('#/') or ref in seen:
            raise ValueError('Qwen3.5 tool parameters require resolvable local schema references')
        seen.add(ref); schema=root
        for key in ref[2:].split('/'):
            schema=schema.get(key.replace('~1','/').replace('~0','~')) if isinstance(schema,dict) else None
        if not isinstance(schema,dict): raise ValueError('Unresolved tool parameter schema')
    kind=schema.get('type')
    if isinstance(kind,str): kinds={kind}
    elif isinstance(kind,list) and all(isinstance(k,str) for k in kind): kinds=set(kind)
    elif 'anyOf' in schema or 'oneOf' in schema:
        branches=schema.get('anyOf',schema.get('oneOf'))
        if not isinstance(branches,list) or not branches: raise ValueError('Invalid tool parameter union')
        kinds=set().union(*(types_of(branch,root,depth+1) for branch in branches))
    else: raise ValueError('Qwen3.5 XML tool arguments require explicit parameter types')
    if not kinds or not kinds<={'string','number','integer','boolean','object','array','null'} or ('string' in kinds and len(kinds)>1):
        raise ValueError('Qwen3.5 XML cannot distinguish string unions losslessly')
    return kinds


def schemas_for(tools):
    result={}
    for tool in tools:
        function=tool['function']; schema=function.get('parameters',{'type':'object','properties':{}})
        if not isinstance(schema,dict) or schema.get('type','object')!='object':
            raise ValueError('Function parameters must describe an object')
        properties=schema.get('properties',{})
        if not isinstance(properties,dict): raise ValueError('Invalid parameter properties')
        result[function['name']]={name:types_of(value,schema) for name,value in properties.items()}
    return result


def serialize_call(name, arguments):
    def safe(value):
        if not isinstance(value,str) or re.search(r'[<>\r\n]',value): raise ValueError('Unrepresentable XML function or parameter name')
        return value
    parts=['<function='+safe(name)+'>\n']
    for key,value in arguments.items():
        text=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        if any(marker in text for marker in ['</parameter>','</function>','</tool_call>']):
            raise ValueError('Argument contains a reserved Qwen3.5 tool delimiter')
        parts.append('<parameter='+safe(key)+'>\n'+text+'\n</parameter>\n')
    return ''.join(parts)+'</function>'


def parse_call(raw, schemas):
    match=re.fullmatch(r'\s*<function=([^<>\r\n]+)>\s*(.*?)\s*</function>\s*',raw,re.S)
    if not match or match[1] not in schemas: raise ValueError('Invalid or undeclared XML function')
    name=match[1]; rest=match[2]; arguments={}
    while rest.strip():
        item=re.match(r'\s*<parameter=([^<>\r\n]+)>(.*?)</parameter>',rest,re.S)
        if not item or item[1] in arguments or item[1] not in schemas[name]:
            raise ValueError('Invalid, duplicate or undeclared XML parameter')
        key=item[1]; value=item[2]
        if value.startswith('\n'): value=value[1:]
        if value.endswith('\n'): value=value[:-1]
        kinds=schemas[name][key]
        if kinds=={'string'}: arguments[key]=value
        else:
            def invalid(_): raise ValueError('Non-finite JSON parameter')
            arguments[key]=json.loads(value,parse_constant=invalid)
            decoded=arguments[key]
            kind='null' if decoded is None else 'boolean' if isinstance(decoded,bool) else 'integer' if isinstance(decoded,int) else 'number' if isinstance(decoded,float) else 'array' if isinstance(decoded,list) else 'object' if isinstance(decoded,dict) else 'string'
            if kind not in kinds and not(kind=='integer' and 'number' in kinds): raise ValueError('XML parameter type differs from its schema')
        rest=rest[item.end():]
    return {'name':name,'arguments':arguments}
