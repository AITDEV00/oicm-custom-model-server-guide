"""External OICM settings. Generate the file from pinned R12, never the prior pod."""
import hashlib, json, os, re, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
T=json.loads((ROOT/'target.json').read_text())
RUN=Path('/tmp/ds41h-adapter')
ENV=RUN/'native.env'
def check(ok,why):
    if not ok: raise RuntimeError(why)
def render(native,config,profile):
    for data,key in ((native,'native_sha256'),(config,'config_sha256')):
        check(hashlib.sha256(data).hexdigest()==T[key],'unexpected pinned config '+key)
    mode=T['profiles'][profile]
    check(native.count(b'ND_DECODE_COPIES=1')==1 and native.count(b'ND_DECODE_MIG=1')==1,'switch drift')
    return native.replace(b'ND_DECODE_COPIES=1',b'ND_DECODE_COPIES='+mode['ND_DECODE_COPIES'].encode())
def settings(profile):
    env=dict(T['shared'],MODEL_ID=T['alias'],NATIVE_ENV=str(ENV),DS41H_PROFILE=profile)
    env.update(T['profiles'][profile])
    return env
def prepare(repo,profile):
    import pwd
    check(os.geteuid()==os.getegid()==10000 and pwd.getpwuid(10000).pw_name=='runner' and 0 not in os.getgroups(),'runner identity mismatch')
    data=render((repo/'deploy/h200/native.env').read_bytes(),(repo/'fpr/config/h200_r11_dynk.env').read_bytes(),profile)
    RUN.mkdir(mode=0o700,exist_ok=True)
    check(not RUN.is_symlink() and RUN.stat().st_uid==os.getuid(),'unexpected state owner')
    RUN.chmod(0o700)
    for f in ('ready','passed','evidence','fail','argv-ok'):
        (RUN/f).unlink(missing_ok=True)
    with tempfile.NamedTemporaryFile(dir=RUN,delete=False) as f:f.write(data)
    os.replace(f.name,ENV)
    print('OICM profile',profile,'native.env SHA256',hashlib.sha256(data).hexdigest(),flush=True)
def normalized(argv):
    # Integrate at the final argument-array boundary of the wrapper. Preserve repeated middleware.
    keys={'--host':'0.0.0.0','--port':'8080','--served-model-name':T['alias'],'--max-model-len':str(T['context']),
          '--tensor-parallel-size':'1','--max-num-seqs':'256','--max-num-batched-tokens':'34048'}
    out=[];i=0;plugin=None
    while i<len(argv):
        arg=argv[i];i+=1
        k,sep,val=arg.partition('=')
        if k not in keys and k!='--tool-parser-plugin':
            out.append(arg);continue
        if not sep:
            check(i<len(argv) and not argv[i].startswith('--'),'missing value '+k)
            val=argv[i];i+=1
        if k=='--tool-parser-plugin':
            check(val and (plugin is None or plugin==val),'plugin conflict');plugin=val
        else:
            defaults={'--served-model-name':'deepseek-v41-flash-h200','--host':'127.0.0.1','--max-model-len':'655360'}
            check(val in (keys[k],defaults.get(k)),'unexpected CLI '+k)
    if plugin:out+=['--tool-parser-plugin',plugin]
    for k,v in keys.items():out.extend([k,v])
    return out
if __name__=='__main__':
    prepare(Path(sys.argv[1]),os.environ['DS41H_PROFILE'])
