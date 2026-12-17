"""Forward logs verbatim and save only engine progress markers for this boot."""
import os, re, subprocess, sys
from config import RUN, ROOT
rx=re.compile(rb'ENG_DECODE_PRECREATE |ENG_PRECAP_DEFER|ENG_MIX_PRECREATE|nd precapture FAILED|c1m_precapture:|native-done transition|PHYS_CXX_IO_LOG:|nd: native decode page copies:|core2b decode refusal|nd EVPROF window|nd ACCSTAT cumulative|steplog |ENGINE_CORE_DEAD')
with (RUN/'evidence').open('wb') as output:
    worker=subprocess.Popen([sys.executable,'-Bu',str(ROOT/'gate.py'),'warm'],stdin=subprocess.DEVNULL)
    collecting=True
    for line in sys.stdin.buffer:
        sys.stdout.buffer.write(line)
        if collecting and rx.search(line):
            try:
                output.write(line[:16384].rstrip()+b'\n');output.flush()
                if output.tell()>32*1024*1024:collecting=False
            except OSError as e:
                collecting=False;print('OICM evidence write failed',e,file=sys.stderr)
        if worker is not None and worker.poll() is not None:
            if worker.returncode:
                print('OICM warm-up failed, keeping readiness closed',worker.returncode,file=sys.stderr)
            worker=None
        if collecting and (RUN/'ready').exists(): collecting=False
