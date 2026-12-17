#!/usr/bin/env python3
import sys
from pathlib import Path
root = Path(sys.argv[1])
for dirname in ('app/oicm/bin', 'build', 'files/tests'):
    path = root / dirname
    assert path.is_dir() and not path.is_symlink(), path
required = ('app/startup.sh', 'app/runtime.sh', 'app/oicm/watch.py',
            'build/native.env', 'build/config.env', 'files/tests/upstream-moe.sha256')
for name in required:
    assert (root / name).is_file(), name
print('complete build context', root)
