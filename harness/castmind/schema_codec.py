"""Strict JSON/schema helpers and Qwen3.5 native tool codec."""
import copy
import hashlib
import json
import math
import re

IDENT = re.compile(r'[A-Za-z_][A-Za-z0-9_.-]*\Z')
CONTROL = re.compile(r'</?(?:tool_call|function|parameter)\b', re.I)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate_json_key')
        result[key] = value
    return result


def loads(text):
    def invalid(_value):
        raise ValueError('nonfinite_json_number')
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=invalid)


def obj(props, required=None):
    return dict(
        type='object',
        properties=props,
        required=list(props) if required is None else list(required),
        additionalProperties=False,
    )


def string(max_len=512, min_len=1):
    return dict(type='string', minLength=min_len, maxLength=max_len)


def enum(*values):
    return dict(type='string', enum=list(values))


def integer(lo=0, hi=100000):
    return dict(type='integer', minimum=lo, maximum=hi)


def number():
    return dict(type='number')


def boolean():
    return dict(type='boolean')


def array(items, lo=0, hi=64):
    return dict(type='array', items=items, minItems=lo, maxItems=hi)


def tool(name, description, params):
    return dict(type='function', function=dict(name=name, description=description, parameters=params))


def validate(value, schema):
    allowed = {
        'type', 'properties', 'required', 'additionalProperties', 'enum',
        'description', 'default', 'items', 'minimum', 'maximum',
        'minItems', 'maxItems', 'minLength', 'maxLength',
    }
    require(isinstance(schema, dict) and not (set(schema) - allowed), 'unsupported_schema_keyword')
    kind = schema.get('type')
    if isinstance(kind, list):
        for choice in kind:
            try:
                validate(value, dict(schema, type=choice))
                return
            except ValueError:
                pass
        raise ValueError('schema_union_type')
    types = {'object': dict, 'array': list, 'string': str, 'integer': int, 'boolean': bool, 'null': type(None)}
    if kind == 'number':
        require(finite(value), 'schema_number')
    elif kind is not None:
        require(kind in types and type(value) is types[kind], 'schema_type_' + str(kind))
    if 'enum' in schema:
        require(any(type(value) is type(v) and value == v for v in schema['enum']), 'schema_enum')
    if kind == 'object':
        props = schema.get('properties', {})
        required = schema.get('required', [])
        require(set(required) <= set(value), 'missing_required_argument')
        if schema.get('additionalProperties', True) is False:
            unknown = set(value) - set(props)
            require(not unknown, f'unknown_argument:{sorted(unknown)}')
        for key, child in value.items():
            require(isinstance(key, str), 'nonstring_argument_key')
            if key in props:
                validate(child, props[key])
    if kind == 'array':
        require('items' in schema, 'array_items_schema_required')
        for child in value:
            validate(child, schema['items'])
    if kind in ('integer', 'number'):
        require(
            ('minimum' not in schema or value >= schema['minimum'])
            and ('maximum' not in schema or value <= schema['maximum']),
            'schema_numeric_range',
        )
    if kind in ('array', 'string'):
        lo, hi = ('minItems', 'maxItems') if kind == 'array' else ('minLength', 'maxLength')
        require(
            (lo not in schema or len(value) >= schema[lo])
            and (hi not in schema or len(value) <= schema[hi]),
            'schema_length',
        )


def schemas_by_name(schemas):
    result = {}
    for schema in schemas or []:
        require(schema.get('type') == 'function', 'schema_function_required')
        fn = schema['function']
        name = fn['name']
        require(isinstance(name, str) and IDENT.fullmatch(name) and name not in result, 'invalid_duplicate_schema_name')
        result[name] = fn['parameters']
    return result


def check_calls(calls, schemas, *, max_calls=3, exclusive=(), allow_same_tool_distinct_args=True):
    require(type(max_calls) is int and max_calls >= 1 and 1 <= len(calls) <= max_calls,
            f'expected 1 to {max_calls} tool calls, got {len(calls)}')
    specs = schemas_by_name(schemas)
    names = []
    seen_ids = set()
    seen_fingerprints = set()
    for call in calls:
        require(set(call) == {'name', 'arguments', 'association_id', 'id_origin', 'provider_id'}, 'canonical_call_fields')
        name = call['name']
        require(name in specs, f'tool not offered in this phase: {name}')
        if not allow_same_tool_distinct_args:
            require(name not in names, f'duplicate tool in turn: {name}')
        validate(call['arguments'], specs[name])
        fp = digest([name, call['arguments']])
        require(fp not in seen_fingerprints, f'duplicate identical tool call in turn: {name}')
        seen_fingerprints.add(fp)
        names.append(name)
        require(call['association_id'] not in seen_ids, 'duplicate_call_identity')
        seen_ids.add(call['association_id'])
    require(not (set(names) & set(exclusive)) or len(names) == 1,
            'exclusive control/decision tool must be called alone')
    return calls


def from_native(native, schemas, *, max_calls=3, exclusive=(), allow_same_tool_distinct_args=True):
    require(isinstance(native, list) and native, 'native_call_list_required')
    result = []
    for raw in native:
        require(
            isinstance(raw, dict)
            and not (set(raw) - {'id', 'type', 'function', 'index'})
            and raw.get('type') == 'function',
            'native_call_shape',
        )
        fn = raw['function']
        require(set(fn) == {'name', 'arguments'}, 'native_function_shape')
        arguments = loads(fn['arguments']) if isinstance(fn['arguments'], str) else copy.deepcopy(fn['arguments'])
        identity = raw.get('id')
        require(isinstance(identity, str) and identity, 'native_call_id_required')
        result.append(dict(
            name=fn['name'],
            arguments=arguments,
            provider_id=identity,
            association_id=identity,
            id_origin='provider',
        ))
    return check_calls(
        result, schemas, max_calls=max_calls, exclusive=exclusive,
        allow_same_tool_distinct_args=allow_same_tool_distinct_args,
    )


def _parameter_value(text, schema):
    if text.startswith('\n'):
        text = text[1:]
    if text.endswith('\n'):
        text = text[:-1]
    kind = schema.get('type')
    if kind == 'string':
        value = text
    elif kind == 'boolean':
        require(text.strip() in ('true', 'false', 'True', 'False'), 'invalid_boolean_literal')
        value = text.strip() in ('true', 'True')
    elif kind == 'null':
        require(text.strip() in ('null', 'None'), 'invalid_null_literal')
        value = None
    elif isinstance(kind, list):
        # Try JSON parse first, fall back to string if string is allowed.
        stripped = text.strip()
        try:
            value = loads(stripped)
        except ValueError:
            if 'string' in kind:
                value = text
            else:
                raise
    else:
        value = loads(text.strip())
    validate(value, schema)
    return value


def from_xml(text, schemas, *, max_calls=3, exclusive=(), allow_same_tool_distinct_args=True):
    require(isinstance(text, str), 'tool_text_required')
    clean = re.sub(r'(?:<\|im_end\|>|<\|endoftext\|>)\s*\Z', '', text).rstrip()
    first = clean.find('<tool_call>')
    require(first >= 0, 'missing_tool_call')
    explanation = clean[:first]
    require(not CONTROL.search(explanation), 'ambiguous_tool_prefix')
    remaining = clean[first:]
    specs = schemas_by_name(schemas)
    calls = []
    pattern = re.compile(r'<tool_call>\s*<function=([A-Za-z_][A-Za-z0-9_.-]*)>(.*?)</function>\s*</tool_call>', re.S)
    param_pattern = re.compile(r'<parameter=([A-Za-z_][A-Za-z0-9_.-]*)>(.*?)</parameter>', re.S)
    while remaining:
        match = pattern.match(remaining)
        require(match is not None, 'unclosed_or_malformed_native_call')
        name, body = match.groups()
        require(name in specs, f'unknown_or_wrong_stage_tool:{name}')
        args = {}
        props = specs[name].get('properties', {})
        body = body.strip()
        while body:
            value_match = param_pattern.match(body)
            require(value_match is not None, 'malformed_native_parameter')
            key, raw_val = value_match.groups()
            require(key in props and key not in args, f'unknown_or_duplicate_parameter:{key}')
            require(not CONTROL.search(raw_val), 'ambiguous_parameter_markup')
            args[key] = _parameter_value(raw_val, props[key])
            body = body[value_match.end():].lstrip()
        index = len(calls)
        calls.append(dict(
            name=name,
            arguments=args,
            provider_id=None,
            association_id=f'internal:ordered:{index}',
            id_origin='internal_ordered_association',
        ))
        remaining = remaining[match.end():].lstrip()
        require(not remaining or remaining.startswith('<tool_call>'), 'prose_after_tool_call')
    check_calls(
        calls, schemas, max_calls=max_calls, exclusive=exclusive,
        allow_same_tool_distinct_args=allow_same_tool_distinct_args,
    )
    return explanation, calls


def semantics(calls):
    return [dict(name=c['name'], arguments=c['arguments']) for c in calls]
