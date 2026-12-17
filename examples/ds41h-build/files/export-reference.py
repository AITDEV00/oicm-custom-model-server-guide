#!/usr/bin/env python3
"""Collect reference IDs from the reviewed checkpoint encoding, never Jinja.

In API mode, materialize the documented FunctionDefinition.model_dump fields
that the C++ frontend supplies. A raw export remains available as a negative
control for null-vs-absent optional fields; it is not hidden by this program.
"""
import argparse
import copy
import json
from pathlib import Path
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument('model', type=Path)
p.add_argument('--api-tools', action='store_true')
a = p.parse_args()
root = a.model.resolve()
if not (root / 'tokenizer.json').is_file() or not (root / 'encoding/encoding.py').is_file():
    p.error('1214 checkpoint tokenizer/reference assets required')
import sys
sys.path.insert(0, str(root / 'encoding'))
import encoding as enc
cases = json.loads(Path('/tmp/ds41h-kit/tools/cases.json').read_text())
tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
if len(cases) != 7:
    raise ValueError('expected the reviewed seven-case corpus')
out = []
for name, messages, kw in cases:
    form = copy.deepcopy(messages)
    if 'tools' in kw:
        tools = copy.deepcopy(kw['tools'])
        if a.api_tools:
            for tool in tools:
                if tool.get('type') != 'function' or not isinstance(tool.get('function'), dict):
                    raise ValueError('only declared function tools are supported')
                fn = tool['function']
                tool['function'] = {key: fn.get(key) for key in ('name', 'description', 'parameters')}
        next(m for m in form if m['role'] == 'system')['tools'] = tools
    prompt = enc.encode_messages(form, thinking_mode='chat' if kw.get('thinking') is False else 'thinking',
                                 add_default_bos_token=True)
    ids = enc.tokenize_prompt(prompt, tokenizer)
    if not ids or any(type(x) is not int or not 0 <= x < 129280 for x in ids):
        raise ValueError('invalid token ID range')
    out.append({'case': name, 'ids': list(map(int, ids))})
print(json.dumps(out, ensure_ascii=False))
