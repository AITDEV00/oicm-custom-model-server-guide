import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, '/app/oicm')
import config

profile = os.environ.get('DS41H_PROFILE', 'fused')
assert profile == 'fused', profile
config.prepare(Path('/srv/ds41h/ds41h'), profile)
root = Path('/tmp/oicm-argv-negative')
root.mkdir(mode=0o700)
binary = root / 'bin/vllm'
binary.parent.mkdir(mode=0o700)
binary.write_text(f'#!{sys.executable}\nfrom pathlib import Path\nPath("/tmp/oicm-argv-negative/executed").write_text("TP4-reached-the-final-executable")\n')
binary.chmod(0o755)
env = {'PATH': os.environ['PATH'], 'VIRTUAL_ENV': str(root), 'DS41H_PROFILE': profile}
env.update(config.settings(profile))
plugin = '/app/oicm/reviewed-tool-parser-plugin.py'
result = subprocess.run(
    ['/app/oicm/bin/vllm', 'serve', '/data-volume', '--host', '127.0.0.1',
     '--max-model-len', '655360', '--served-model-name', 'deepseek-v41-flash-h200',
     '--tool-parser-plugin', plugin, '--tensor-parallel-size', '4'],
    env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
print(result.stdout, end='')
print(result.stderr, end='')
assert result.returncode != 0, result.returncode
assert 'unexpected CLI --tensor-parallel-size' in result.stderr, result.stderr
assert not (Path('/tmp/ds41h-adapter') / 'argv-ok').exists()
assert not (root / 'executed').exists(), 'invalid TP=4 reached the final executable'
print('launcher-normalization NEGATIVE PASS: TP=4 rejected and no vLLM executed')
