"""Qwen XML function dialect codec, parameterized by delimiter tags.

Delimiter tags come from the selected dialect definition (``dialects/*.json``)
rather than module constants. No XML entity expansion: the training template
uses literal delimiter text. Parameter schemas may mix `string` with other JSON
kinds (for example ``["string","null"]`` or boolean-or-string unions); a
literal is decoded as JSON when it matches one of the declared kinds, otherwise
it stays the raw string.
"""
import json
import re


class _NonFinite(ValueError):
    pass


def types_of(schema, root, depth=0):
    if depth>16 or not isinstance(schema,dict): raise ValueError('Unsupported recursive or malformed tool parameter schema')
    seen=set()
    while '$ref' in schema:
        ref=schema['$ref']
        if not isinstance(ref,str) or not ref.startswith('#/') or ref in seen:
            raise ValueError('XML tool parameters require resolvable local schema references')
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
    else: raise ValueError('XML tool arguments require explicit parameter types')
    if not kinds or not kinds<={'string','number','integer','boolean','object','array','null'}:
        raise ValueError('XML tool arguments require JSON-serializable parameter types')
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


def _tags(tags):
    required=('functionOpen','functionClose','functionEnd','parameterOpen','parameterClose','parameterEnd')
    if not isinstance(tags,dict) or any(not isinstance(tags.get(key),str) or not tags[key] for key in required):
        raise ValueError('XML dialect requires complete delimiter tags')
    return tags


def serialize_call(name, arguments, tags, reserved=()):
    tags=_tags(tags)
    markers=[tags['parameterEnd'],tags['functionEnd'],*reserved]
    def safe(value):
        if not isinstance(value,str) or re.search(r'[<>\r\n]',value): raise ValueError('Unrepresentable XML function or parameter name')
        return value
    parts=[tags['functionOpen']+safe(name)+tags['functionClose']+'\n']
    for key,value in arguments.items():
        text=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        if any(marker in text for marker in markers):
            raise ValueError('Argument contains a reserved XML tool delimiter')
        parts.append(tags['parameterOpen']+safe(key)+tags['parameterClose']+'\n'+text+'\n'+tags['parameterEnd']+'\n')
    return ''.join(parts)+tags['functionEnd']


def parse_call(raw, schemas, tags):
    tags=_tags(tags)
    fo,fc,fe=tags['functionOpen'],tags['functionClose'],tags['functionEnd']
    po,pc,pe=tags['parameterOpen'],tags['parameterClose'],tags['parameterEnd']
    match=re.fullmatch(r'\s*'+re.escape(fo)+r'([^<>\r\n]+)'+re.escape(fc)+r'\s*(.*?)\s*'+re.escape(fe)+r'\s*',raw,re.S)
    if not match or match[1] not in schemas: raise ValueError('Invalid or undeclared XML function')
    name=match[1]; rest=match[2]; arguments={}
    parameter=re.compile(r'\s*'+re.escape(po)+r'([^<>\r\n]+)'+re.escape(pc)+r'(.*?)'+re.escape(pe),re.S)
    while rest.strip():
        item=parameter.match(rest)
        if not item or item[1] in arguments or item[1] not in schemas[name]:
            raise ValueError('Invalid, duplicate or undeclared XML parameter')
        key=item[1]; value=item[2]
        if value.startswith('\n'): value=value[1:]
        if value.endswith('\n'): value=value[:-1]
        kinds=schemas[name][key]
        if kinds=={'string'}: arguments[key]=value
        else:
            def invalid(_): raise _NonFinite('Non-finite JSON parameter')
            try:
                decoded=json.loads(value,parse_constant=invalid)
            except _NonFinite:
                raise ValueError('Non-finite JSON parameter')
            except ValueError:
                if 'string' not in kinds: raise ValueError('XML parameter must be valid JSON for its schema')
                arguments[key]=value
            else:
                kind='null' if decoded is None else 'boolean' if isinstance(decoded,bool) else 'integer' if isinstance(decoded,int) else 'number' if isinstance(decoded,float) else 'array' if isinstance(decoded,list) else 'object' if isinstance(decoded,dict) else 'string'
                if kind in kinds or (kind=='integer' and 'number' in kinds): arguments[key]=decoded
                elif 'string' in kinds: arguments[key]=value
                else: raise ValueError('XML parameter type differs from its schema')
        rest=rest[item.end():]
    return {'name':name,'arguments':arguments}
