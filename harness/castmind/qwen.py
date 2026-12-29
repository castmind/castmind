"""Qwen3.5 prompt encoding and tool call conversion."""
import copy
import json
from pathlib import Path
from castmind.schema_codec import from_native,from_xml
from castmind.contract import EXCLUSIVE_TOOLS


class ReplyFormatError(ValueError):
    """A model reply could not be converted to tool calls."""

def normalized(messages,tools):
    result=copy.deepcopy(messages)
    for m in result:
        if m['role']!='assistant' or not m.get('tool_calls'):continue
        calls=from_native(m['tool_calls'],tools,max_calls=5,exclusive=EXCLUSIVE_TOOLS)
        for tc,c in zip(m['tool_calls'],calls,strict=True):
            tc['function']={'name':c['name'],'arguments':c['arguments']}
    return result

def compiler(model):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
    def error(msg):raise ValueError(msg)
    env.globals['raise_exception']=error
    env.filters['tojson']=lambda v,ensure_ascii=False,**kw:json.dumps(v,ensure_ascii=ensure_ascii,allow_nan=False,**kw)
    return env.from_string((Path(model)/'chat_template.jinja').read_text(encoding='utf8'))

def encode_qwen(tok,text):
    pieces=text.split('<|im_start|>assistant\n<think>\n')
    prefix='<|im_start|>assistant\n<think>\n'
    out=[];bounds={}
    def add(s,off):
        if not s:return
        e=tok.encode(s,add_special_tokens=False)
        for k,(a,b) in enumerate(e.offsets):bounds[off+b]=len(out)+k+1
        out.extend(e.ids)
    offset=0
    for j,piece in enumerate(pieces):
        if j:add(prefix,offset);offset+=len(prefix)
        add(piece,offset);offset+=len(piece)
    return out,bounds

def reply_native(text,tools,uid):
    if not isinstance(text, str) or '</think>' not in text:
        raise ReplyFormatError('unclosed_thinking')
    reason,body=text.split('</think>',1)
    try:
        explanation,calls=from_xml(body.strip(),tools,max_calls=5,exclusive=EXCLUSIVE_TOOLS)
    except ValueError as exc:
        raise ReplyFormatError('invalid_tool_call') from exc
    return dict(role='assistant',content=explanation.strip() or None,reasoning_content=reason.removeprefix('<think>').strip(),
                tool_calls=[dict(type='function',id=f'qwen-{uid}-{i}',function=dict(name=c['name'],arguments=json.dumps(c['arguments'],ensure_ascii=False,allow_nan=False))) for i,c in enumerate(calls)])


def prompt(body,tpl,tok):
    if body['thinking']['type'] != 'enabled':
        raise ValueError('CastMind-M1 requires thinking mode')
    msgs=normalized(body['messages'],body['tools'])
    text=tpl.render(messages=msgs,tools=body['tools'],enable_thinking=True,add_generation_prompt=True)
    if not text.endswith('<|im_start|>assistant\n<think>\n'):
        raise ValueError('Expected the CastMind-M1 generation prefix')
    ids,_=encode_qwen(tok,text)
    return ids
