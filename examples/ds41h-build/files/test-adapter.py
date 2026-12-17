import hashlib
import json
import os
from pathlib import Path

app = Path('/app')
adapter = app / 'oicm'
assert os.getuid() == os.getgid() == 10000, (os.getuid(), os.getgid())
assert (app / 'startup.sh').stat().st_mode & 0o111
assert (app / 'runtime.sh').stat().st_mode & 0o111
assert (adapter / 'bin/vllm').stat().st_mode & 0o111
assert (adapter / 'vllm.sh').is_file()
sources = {str(p.relative_to(adapter)): hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted(adapter.rglob('*')) if p.is_file()}
assert sources == json.loads(Path('/opt/ds41h-build/adapter-sha256.json').read_text())
for name in ('ND_DECODE_COPIES=1', 'ND_DECODE_MIG=1'):
    assert name in (Path('/srv/ds41h/ds41h/deploy/h200/native.env').read_text())
print('adapter bytes, executable modes, identity and upstream switch inputs verified')
