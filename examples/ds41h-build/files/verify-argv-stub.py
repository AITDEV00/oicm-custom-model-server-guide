import json
import os
from pathlib import Path
import sys

actual = sys.argv
expected = {
    '--host': '0.0.0.0',
    '--port': '8080',
    '--served-model-name': 'deepseek-ai/DeepSeek-V4.1-Flash',
    '--max-model-len': '524288',
    '--tensor-parallel-size': '1',
    '--max-num-seqs': '256',
    '--max-num-batched-tokens': '34048',
}
for key, value in expected.items():
    assert actual.count(key) == 1, (key, actual)
    assert actual[actual.index(key) + 1] == value, (key, actual)
assert actual[1:3] == ['serve', '/data-volume'], actual
assert actual.count('--trust-remote-code') == 1
assert actual.count('--tool-parser-plugin') == 1
root = os.environ['NATIVE_ROOT']
assert actual[actual.index('--tool-parser-plugin') + 1] == root + '/plugins/dsml_roundtrip.py'
assert os.environ['ENG_PM_FUSED'] == '1'
assert os.environ['ENG_MOE_CXX_FUSED'] == '1'
assert os.environ['ND_DECODE_COPIES'] == '0'
assert os.environ['ND_DECODE_MIG'] == '1'
assert os.environ['VLLM_USE_RUST_FRONTEND'] == '1'
assert os.environ['VLLM_RUST_FRONTEND_PATH'] == root + '/frontend_cxx/build/frontend_cxx'
middleware = [actual[i + 1] for i, v in enumerate(actual[:-1]) if v == '--middleware']
assert middleware == ['adapter.responses_store.BoundedStore', 'adapter.sampling_guard.SamplingGuard'], middleware
assert os.getpid() == 1, os.getpid()
assert int((Path('/tmp/ds41h-adapter') / 'argv-ok').read_text()) == os.getpid()
Path('/tmp/oicm-argv-check/received.json').write_text(json.dumps(actual))
print('launcher-normalization PASS: PID1, tool parser, endpoint, model and both middleware arguments')
