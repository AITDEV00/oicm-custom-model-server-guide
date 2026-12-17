"""Stage the external OICM adapter without modifying the upstream engine repository."""
import shutil
from pathlib import Path


def stage(startup, runtime, target, adapter):
    startup, runtime, target, adapter = map(Path, (startup, runtime, target, adapter))
    if startup.is_symlink() or runtime.is_symlink():
        raise ValueError('unsafe staging links')
    start, run = startup.read_text(), runtime.read_text()
    if start.count('set -eo pipefail\n') != 1 or start.count('exec /app/runtime.sh') != 1:
        raise ValueError('review startup interface drift')
    if run.count('\nexec bash scripts/serve_fpr.sh') != 1:
        raise ValueError('review runtime interface drift')
    if target.exists() or startup.parent == Path('/app'):
        raise ValueError('use a fresh staging tree exactly once')
    if not adapter.is_dir() or adapter.is_symlink():
        raise ValueError('invalid adapter source')
    start = start.replace('set -eo pipefail\n', '''set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1
export DS41H_PROFILE="${DS41H_PROFILE:-safe}"
export NATIVE_ENV=/tmp/ds41h-adapter/native.env
python3 -B /app/oicm/config.py /srv/ds41h/ds41h
''', 1)
    start = start.replace('exec /app/runtime.sh',
                          'exec /app/runtime.sh > >(python3 -Bu /app/oicm/watch.py) 2>&1', 1)
    run = run.replace('\nexec bash scripts/serve_fpr.sh',
                      '\nsource /app/oicm/vllm.sh\nexec bash scripts/serve_fpr.sh', 1)
    shutil.copytree(adapter, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name, text in ((startup, start), (runtime, run)):
        name.write_text(text)
        name.chmod(0o755)
    (target / 'bin/vllm').chmod(0o755)
